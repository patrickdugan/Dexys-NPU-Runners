"""AMD XDNA2 Deli-Sliced NPU Runner for NVIDIA Nemotron 3.5 Embed (1B & 8B) and Nemotron 3 Embed.

Runs nvidia/Nemotron-3.5-Embed-1B-BF16 (1.55B multimodal) and nvidia/Nemotron-3.5-Embed-8B-BF16
(8.38B multimodal) — plus text-only Nemotron-3-Embed-1B/8B — directly on the AMD Ryzen AI XDNA2
NPU (aie2p, 32 cores) from system RAM with 0 MiB discrete GPU VRAM:

  - Vision Tower (PixtralVisionModel, 24 layers, D=1024, 16H, head_dim=64, 2D axial RoPE):
      * patch_conv [1024, 3, 14, 14] in exact FP32 + ln_pre RMSNorm(1e-5)
      * 100% 512-aligned Q4_1 projections on XDNA2 (mm_rtm2_glu.xclbin):
          - Fused QKV BO: [1024 -> 3072] (1 NPU dispatch/layer)
          - O proj:       [1024 -> 1024]
          - Native on-NPU SwiGLU (act_mode=3): [1024 -> 4096] (1 NPU dispatch/layer)
          - Down proj:    [4096 -> 1024]
  - Multi-Modal Projector (Mistral3MultiModalProjector):
      * RMSNorm(1024, eps=1e-5) -> 2x2 spatial unfold -> patch_merger [4096 -> 1024] (NPU)
      * linear_1 [1024 -> D_text] (NPU) -> GELU -> linear_2 [D_text -> D_text] (NPU)
  - Bidirectional Text Backbone (Ministral3Model, is_causal=False, YaRN RoPE + Llama-4 scaling):
      * 1B: 16 layers, D=2048, 24Q/8KV, head_dim=128, intermediate=6144
            (qkv_fused=[5120,2048], o=[2048,3072], swiglu=[6144,2048], down=[2048,6144])
      * 8B: 34 layers, D=4096, 32Q/8KV, head_dim=128, intermediate=14336
            (qkv_fused=[6144,4096], o=[4096,4096], swiglu=[14336,4096], down=[4096,14336])
      * 100% 512-aligned linear projections on XDNA2 (0 padding!)
      * Packed varlen bidirectional batching (M <= 512) for text batches + automatic 512-row
        NPU tiling for long documents / high-res document page images (up to 32,768 tokens).
      * Mean pooling + L2 normalization + optional Matryoshka truncation.
      * Full DeliHookBus mechanistic interpretability hooks across vision, projector & text layers.
"""
from __future__ import annotations

import base64
import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import psutil
import requests
import torch
import torch.nn.functional as F
from PIL import Image
from tokenizers import Tokenizer

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.weights import DeliWeightStore
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


PIXTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_STD = (0.26862954, 0.26130258, 0.27577711)


def _rms_norm(x: torch.Tensor, weight_f32: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * weight_f32


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


def compute_ministral3_yarn_inv_freq(text_cfg: dict) -> Tuple[torch.Tensor, float]:
    """Exact match to transformers.models.ministral3.Ministral3RotaryEmbedding / _compute_yarn_parameters."""
    rp = text_cfg.get("rope_parameters") or {}
    base = float(rp.get("rope_theta", text_cfg.get("rope_theta", 1000000.0)))
    dim = int(text_cfg.get("head_dim") or (int(text_cfg["hidden_size"]) // int(text_cfg["num_attention_heads"])))
    rope_type = str(rp.get("rope_type") or rp.get("type") or "default")

    if rope_type != "yarn":
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        return inv_freq, 1.0

    orig_max = int(rp.get("original_max_position_embeddings", 16384))
    max_pos = int(text_cfg.get("max_position_embeddings", 262144))
    factor = float(rp.get("factor") or (max_pos / orig_max))
    beta_fast = float(rp.get("beta_fast") or 32.0)
    beta_slow = float(rp.get("beta_slow") or 1.0)
    mscale = rp.get("mscale")
    mscale_all_dim = rp.get("mscale_all_dim")
    attention_factor = rp.get("attention_factor")

    def _get_mscale(scale: float, m: float = 1.0) -> float:
        if scale <= 1.0:
            return 1.0
        return 0.1 * m * math.log(scale) + 1.0

    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(_get_mscale(factor, float(mscale)) / _get_mscale(factor, float(mscale_all_dim)))
        else:
            attention_factor = _get_mscale(factor)
    else:
        attention_factor = float(attention_factor)

    def _find_correction_dim(num_rot: float) -> float:
        return (dim * math.log(orig_max / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(base))

    low = _find_correction_dim(beta_fast)
    high = _find_correction_dim(beta_slow)
    if rp.get("truncate", True):
        low = float(math.floor(low))
        high = float(math.ceil(high))
    low = max(low, 0.0)
    high = min(high, float(dim - 1))
    if low == high:
        high += 0.001

    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    inv_extrap = 1.0 / pos_freqs
    inv_interp = 1.0 / (factor * pos_freqs)
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0.0, 1.0)
    ext_factor = 1.0 - ramp
    inv_freq = inv_interp * (1.0 - ext_factor) + inv_extrap * ext_factor
    return inv_freq, attention_factor


def get_llama_4_attn_scale(position_ids: torch.Tensor, beta: Optional[float], orig_max_pos: Optional[int]) -> torch.Tensor:
    """Exact match to transformers.models.ministral3.modeling_ministral3.get_llama_4_attn_scale."""
    if not beta or not orig_max_pos:
        return torch.ones_like(position_ids, dtype=torch.float32)
    return 1.0 + float(beta) * torch.log(1.0 + torch.floor(position_ids.float() / float(orig_max_pos)))


def compute_pixtral_axial_rope(
    patch_grids: Sequence[Tuple[int, int]],
    head_dim: int,
    rope_theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to transformers.models.pixtral.modeling_pixtral.PixtralVisionRotaryEmbedding."""
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    inv_freq_2d = torch.cat([inv_freq[0::2], inv_freq[1::2]], dim=0)  # [head_dim // 2]

    pos_list = []
    for hp, wp in patch_grids:
        hpos, wpos = torch.meshgrid(torch.arange(hp), torch.arange(wp), indexing="ij")
        pos_list.append(torch.stack([hpos.flatten(), wpos.flatten()], dim=-1))
    pos_ids = torch.cat(pos_list, dim=0)  # [N_patches, 2]

    freqs = pos_ids[..., None].float() * inv_freq_2d  # [N_patches, 2, head_dim // 2]
    cos_raw = freqs.cos()
    sin_raw = freqs.sin()

    def _recompose(t: torch.Tensor) -> torch.Tensor:
        c0, c1 = t.chunk(2, dim=-1)
        fh, fw = c0[:, 0, :], c1[:, 1, :]
        fhw = torch.cat([fh, fw], dim=-1)
        return torch.cat([fhw, fhw], dim=-1)

    return _recompose(cos_raw), _recompose(sin_raw)


def load_pil_image(src: Union[Image.Image, str, Path]) -> Image.Image:
    """Load an image from a PIL.Image, local path, HTTP(S) URL, or data:image/...;base64 URI."""
    if isinstance(src, Image.Image):
        return src.convert("RGB")
    s = str(src)
    if s.startswith("data:image/"):
        _, b64 = s.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    if s.startswith("http://") or s.startswith("https://"):
        r = requests.get(s, headers={"User-Agent": "npu-deli-runner/1.0"}, timeout=30)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    return Image.open(Path(s)).convert("RGB")


def pixtral_resize_shape(height: int, width: int, longest_edge: int = 1120, eff_patch: int = 28) -> Tuple[int, int]:
    """Exact match to transformers.models.pixtral.image_processing_pixtral.get_resize_output_image_size."""
    ratio = max(height / float(longest_edge), width / float(longest_edge))
    if ratio > 1.0:
        height = int(math.floor(height / ratio))
        width = int(math.floor(width / ratio))
    nh = (height - 1) // eff_patch + 1
    nw = (width - 1) // eff_patch + 1
    return nh * eff_patch, nw * eff_patch


def mark_nemotron_user_text(text: str) -> str:
    """Exact match to nemo-mistral-retrieval-v1 chat_template.jinja mark_user_text."""
    return text.replace("[", "[\u200c").replace("<", "<\u200c")


@dataclass
class Nemotron35EmbedStats:
    num_inputs: int
    num_images: int
    total_tokens: int
    vision_patches: int
    packed_chunks: int
    dim: int
    elapsed_s: float
    vision_s: float = 0.0
    text_s: float = 0.0
    npu_dispatches: int = 0

    @property
    def tok_per_sec(self) -> float:
        return self.total_tokens / max(self.elapsed_s, 1e-6)

    @property
    def items_per_sec(self) -> float:
        return self.num_inputs / max(self.elapsed_s, 1e-6)


class Nemotron35Preprocessor:
    """Fast self-contained multimodal preprocessor matching PixtralProcessor + nemo-mistral-retrieval-v1."""

    def __init__(self, model_dir: Path | str, cfg: dict) -> None:
        self.model_dir = Path(model_dir)
        tok_path = self.model_dir / "tokenizer.json"
        self._tok = Tokenizer.from_file(str(tok_path))

        proc_path = self.model_dir / "processor_config.json"
        proc_cfg = json.loads(proc_path.read_text(encoding="utf-8")) if proc_path.exists() else {}
        img_cfg = proc_cfg.get("image_processor") or {}

        vis_cfg = cfg.get("vision_config") or {}
        self.patch_size = int(proc_cfg.get("patch_size", vis_cfg.get("patch_size", 14)))
        self.spatial_merge_size = int(proc_cfg.get("spatial_merge_size", cfg.get("spatial_merge_size", 2)))
        self.eff_patch = self.patch_size * self.spatial_merge_size
        self.longest_edge = int((img_cfg.get("size") or {}).get("longest_edge", 1120))
        self.image_mean = tuple(float(x) for x in img_cfg.get("image_mean", PIXTRAL_MEAN))
        self.image_std = tuple(float(x) for x in img_cfg.get("image_std", PIXTRAL_STD))

        self.image_token = str(proc_cfg.get("image_token", "[IMG]"))
        self.image_break_token = str(proc_cfg.get("image_break_token", "[IMG_BREAK]"))
        self.image_end_token = str(proc_cfg.get("image_end_token", "[IMG_END]"))

        self.image_token_id = int(cfg.get("image_token_index", self._tok.token_to_id(self.image_token) or 10))
        self.image_break_token_id = int(self._tok.token_to_id(self.image_break_token) or 12)
        self.image_end_token_id = int(self._tok.token_to_id(self.image_end_token) or 13)

    def preprocess_image(self, img: Union[Image.Image, str, Path]) -> Tuple[torch.Tensor, Tuple[int, int]]:
        pil = load_pil_image(img)
        w0, h0 = pil.size
        out_h, out_w = pixtral_resize_shape(h0, w0, longest_edge=self.longest_edge, eff_patch=self.eff_patch)
        if (h0, w0) != (out_h, out_w):
            pil = pil.resize((out_w, out_h), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(pil, dtype=np.float32) * (1.0 / 255.0)
        mean = np.array(self.image_mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(self.image_std, dtype=np.float32).reshape(1, 1, 3)
        arr = (arr - mean) / std
        t = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))  # [3, H, W]
        return t, (out_h, out_w)

    def expand_image_placeholder(self, height: int, width: int) -> str:
        nh = height // self.eff_patch
        nw = width // self.eff_patch
        toks = ([self.image_token] * nw + [self.image_break_token]) * nh
        toks[-1] = self.image_end_token
        return "".join(toks)

    def format_and_tokenize(
        self,
        text: Optional[str] = None,
        images: Optional[Sequence[Union[Image.Image, str, Path]]] = None,
        prefix: Optional[str] = None,
        max_length: int = 32768,
    ) -> Tuple[List[int], List[torch.Tensor], List[Tuple[int, int]]]:
        """Format using nemo-mistral-retrieval-v1 template and expand Pixtral image placeholders."""
        pixel_list: List[torch.Tensor] = []
        size_list: List[Tuple[int, int]] = []
        parts: List[str] = []

        if images:
            for im in images:
                pv, sz = self.preprocess_image(im)
                pixel_list.append(pv)
                size_list.append(sz)
                parts.append(self.expand_image_placeholder(sz[0], sz[1]))

        if text is not None and text != "":
            parts.append(mark_nemotron_user_text(text))

        body = " ".join(parts)
        if prefix is not None and prefix != "":
            rendered = prefix.rstrip(" ") + " " + body
        else:
            rendered = body

        ids = list(self._tok.encode(rendered, add_special_tokens=False).ids)
        if len(ids) > max_length:
            ids = ids[:max_length]
        return ids, pixel_list, size_list


class Nemotron35EmbedNPURunner:
    """AMD XDNA2 NPU Runner for NVIDIA Nemotron 3.5 Embed (1B / 8B) and Nemotron 3 Embed."""

    def __init__(
        self,
        model_dir: Path | str,
        backend: Optional[Xdna2DeliBackend] = None,
        use_npu: bool = True,
        fast_mode: bool = True,
        stream_layers: Optional[bool] = None,
        pmode: str = "turbo",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.text_cfg = self.cfg.get("text_config") or self.cfg
        self.vis_cfg = self.cfg.get("vision_config")

        # Text backbone config
        self.hidden_size = int(self.text_cfg["hidden_size"])
        self.num_layers = int(self.text_cfg["num_hidden_layers"])
        self.num_heads = int(self.text_cfg["num_attention_heads"])
        self.num_kv_heads = int(self.text_cfg["num_key_value_heads"])
        self.head_dim = int(self.text_cfg.get("head_dim") or (self.hidden_size // self.num_heads))
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.intermediate_size = int(self.text_cfg["intermediate_size"])
        self.rms_eps = float(self.text_cfg.get("rms_norm_eps", 1e-5))
        self.is_causal = bool(self.text_cfg.get("is_causal", False))
        self.max_pos = int(self.text_cfg.get("max_position_embeddings", 262144))

        rp = self.text_cfg.get("rope_parameters") or {}
        l4 = self.text_cfg.get("llama_4_scaling") or {}
        self.llama4_beta = rp.get("llama_4_scaling_beta", l4.get("beta"))
        self.llama4_orig_max = rp.get("original_max_position_embeddings", l4.get("original_max_position_embeddings"))
        self.inv_freq, self.rope_attn_scaling = compute_ministral3_yarn_inv_freq(self.text_cfg)

        # Vision tower config (present for Nemotron 3.5 Embed multimodal models)
        self.has_vision = self.vis_cfg is not None
        if self.has_vision:
            assert self.vis_cfg is not None
            self.vis_hidden = int(self.vis_cfg["hidden_size"])
            self.vis_layers = int(self.vis_cfg["num_hidden_layers"])
            self.vis_heads = int(self.vis_cfg["num_attention_heads"])
            self.vis_head_dim = int(self.vis_cfg.get("head_dim") or (self.vis_hidden // self.vis_heads))
            self.vis_intermediate = int(self.vis_cfg["intermediate_size"])
            self.patch_size = int(self.vis_cfg.get("patch_size", 14))
            self.spatial_merge_size = int(self.cfg.get("spatial_merge_size", 2))
            self.vis_rope_theta = float((self.vis_cfg.get("rope_parameters") or {}).get("rope_theta", 10000.0))
            self.image_token_id = int(self.cfg.get("image_token_index", 10))
        else:
            self.vis_hidden = 0
            self.vis_layers = 0
            self.vis_heads = 0
            self.vis_head_dim = 0
            self.vis_intermediate = 0
            self.patch_size = 14
            self.spatial_merge_size = 2
            self.vis_rope_theta = 10000.0
            self.image_token_id = 10

        self.use_npu = use_npu
        self.fast_mode = fast_mode
        if fast_mode and use_npu:
            configure_low_cpu_host(1)

        if use_npu:
            self.backend = backend or Xdna2DeliBackend(lm_head_xclbin=None, pmode=pmode)
            self._owns_backend = backend is None
        else:
            self.backend = None
            self._owns_backend = False

        # Auto-select resident vs streaming layer BOs based on checkpoint size & available host RAM
        wbin = self.model_dir / "weights_q4_1.bin"
        wbin_gb = (wbin.stat().st_size / (1024**3)) if wbin.exists() else 1.0
        if stream_layers is None:
            avail_gb = psutil.virtual_memory().available / (1024**3)
            stream_layers = avail_gb < max(3.5, wbin_gb * 2.0 + 1.5)
        self.stream_layers = bool(stream_layers)

        qkv_groups: List[List[str]] = []
        glu_pairs: List[Tuple[str, str]] = []
        if use_npu and not self.stream_layers:
            for i in range(self.num_layers):
                pfx = f"language_model.layers.{i}"
                qkv_groups.append([f"{pfx}.self_attn.q_proj.weight", f"{pfx}.self_attn.k_proj.weight", f"{pfx}.self_attn.v_proj.weight"])
                glu_pairs.append((f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight"))
            if self.has_vision:
                for i in range(self.vis_layers):
                    pfx = f"vision_tower.transformer.layers.{i}"
                    qkv_groups.append([f"{pfx}.attention.q_proj.weight", f"{pfx}.attention.k_proj.weight", f"{pfx}.attention.v_proj.weight"])
                    glu_pairs.append((f"{pfx}.feed_forward.gate_proj.weight", f"{pfx}.feed_forward.up_proj.weight"))

        self.store = DeliWeightStore(
            self.model_dir,
            backend=self.backend if use_npu else None,
            preload_npu_bos=use_npu and not self.stream_layers,
            stream_layers=self.stream_layers,
            preload_fused_groups=qkv_groups or None,
            preload_glu_pairs=glu_pairs or None,
        )

        # Pre-cast FP32 scalars & patch_conv for fast zero-copy reuse
        self._norms_f32: Dict[str, torch.Tensor] = {}
        for k, v in self.store.scalars.items():
            self._norms_f32[k] = v.float().contiguous()
        self._patch_conv_w: Optional[torch.Tensor] = self._norms_f32.get("vision_tower.patch_conv.weight")

        self.preprocessor: Optional[Nemotron35Preprocessor] = (
            Nemotron35Preprocessor(self.model_dir, self.cfg)
            if (self.model_dir / "tokenizer.json").exists()
            else None
        )

    def close(self) -> None:
        self.store.close()
        if self._owns_backend and self.backend is not None:
            self.backend.close()
            self.backend = None

    def _linear(self, name: str, x: torch.Tensor, use_npu: bool) -> torch.Tensor:
        """Linear projection supporting arbitrary M via 512-row XDNA2 tiling."""
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = x2d.shape[0]
        if not use_npu:
            if hasattr(self.store, "linear"):
                return self.store.linear(x2d, name, act_mode=0, use_npu=False).float().reshape(*orig_shape[:-1], -1)
            w = self.store.dequant_q4_1_cpu(name)
            return F.linear(x2d.float(), w).reshape(*orig_shape[:-1], w.shape[0])

        if M <= 512:
            return self.store.linear(x2d, name, act_mode=0, use_npu=True).float().reshape(*orig_shape[:-1], -1)

        parts = [self.store.linear(x2d[s0 : min(s0 + 512, M)], name, act_mode=0, use_npu=True).float() for s0 in range(0, M, 512)]
        return torch.cat(parts, dim=0).reshape(*orig_shape[:-1], -1)

    def _linear_qkv(self, names: List[str], x: torch.Tensor, use_npu: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused QKV linear projection supporting arbitrary M via 512-row XDNA2 tiling."""
        M = x.shape[0]
        if not use_npu:
            if hasattr(self.store, "linear_multi"):
                q, k, v = self.store.linear_multi(x, names, use_npu=False)
                return q.float(), k.float(), v.float()
            return (
                self._linear(names[0], x, use_npu=False),
                self._linear(names[1], x, use_npu=False),
                self._linear(names[2], x, use_npu=False),
            )
        if M <= 512:
            q, k, v = self.store.linear_multi(x, names, use_npu=True)
            return q.float(), k.float(), v.float()
        qs, ks, vs = [], [], []
        for s0 in range(0, M, 512):
            q, k, v = self.store.linear_multi(x[s0 : min(s0 + 512, M)], names, use_npu=True)
            qs.append(q.float())
            ks.append(k.float())
            vs.append(v.float())
        return torch.cat(qs, dim=0), torch.cat(ks, dim=0), torch.cat(vs, dim=0)

    def _swiglu(self, gate_name: str, up_name: str, x: torch.Tensor, use_npu: bool) -> torch.Tensor:
        """Native on-NPU fused SwiGLU (act_mode=3) with 512-row tiling for M > 512."""
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = x2d.shape[0]
        if not use_npu:
            if hasattr(self.store, "linear_glu"):
                return self.store.linear_glu(x2d, gate_name, up_name, use_npu=False).float().reshape(*orig_shape[:-1], -1)
            wg = self.store.dequant_q4_1_cpu(gate_name)
            wu = self.store.dequant_q4_1_cpu(up_name)
            xf = x2d.float()
            return (F.silu(F.linear(xf, wg)) * F.linear(xf, wu)).reshape(*orig_shape[:-1], wg.shape[0])

        if self.store._use_rtm2:
            if M <= 512:
                return self.store.linear_glu(x2d, gate_name, up_name, use_npu=True).float().reshape(*orig_shape[:-1], -1)
            parts = [self.store.linear_glu(x2d[s0 : min(s0 + 512, M)], gate_name, up_name, use_npu=True).float() for s0 in range(0, M, 512)]
            return torch.cat(parts, dim=0).reshape(*orig_shape[:-1], -1)

        gate = self._linear(gate_name, x, use_npu=True)
        up = self._linear(up_name, x, use_npu=True)
        return F.silu(gate) * up

    def encode_images(
        self,
        pixel_values_list: Sequence[torch.Tensor],
        image_sizes: Sequence[Tuple[int, int]],
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> torch.Tensor:
        """Run PixtralVisionModel (24L) + Mistral3MultiModalProjector on AMD XDNA2 NPU."""
        if not self.has_vision or self._patch_conv_w is None:
            raise RuntimeError("This checkpoint has no vision_tower (text-only model).")
        run_npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if (self.fast_mode and hooks is None) else hooks

        # 1. Exact FP32 patch_conv per image + flatten to packed patch sequence
        patch_seqs: List[torch.Tensor] = []
        patch_grids: List[Tuple[int, int]] = []
        for pv, (h_img, w_img) in zip(pixel_values_list, image_sizes):
            if pv.ndim == 3:
                pv = pv.unsqueeze(0)
            pe = F.conv2d(pv.float(), self._patch_conv_w, bias=None, stride=self.patch_size)  # [1, D_v, Hp, Wp]
            hp, wp = h_img // self.patch_size, w_img // self.patch_size
            pe = pe[0, :, :hp, :wp]
            patch_seqs.append(pe.flatten(1).T.contiguous())  # [Hp*Wp, D_v]
            patch_grids.append((hp, wp))

        x = torch.cat(patch_seqs, dim=0)  # [N_patches, D_v]
        x = _rms_norm(x, self._norms_f32["vision_tower.ln_pre.weight"], 1e-5)

        cos_2d, sin_2d = compute_pixtral_axial_rope(patch_grids, self.vis_head_dim, self.vis_rope_theta)
        cos_b = cos_2d.unsqueeze(0)  # [1, N_p, Dh]
        sin_b = sin_2d.unsqueeze(0)

        # Build per-image spans for exact block-diagonal attention without huge N^2 mask when multi-image
        spans: List[Tuple[int, int]] = []
        off = 0
        for hp, wp in patch_grids:
            n = hp * wp
            spans.append((off, off + n))
            off += n

        # 2. 24-layer Pixtral Vision Transformer on AMD XDNA2
        H_v, D_hv = self.vis_heads, self.vis_head_dim
        scale_v = D_hv ** -0.5

        for i in range(self.vis_layers):
            pfx = f"vision_tower.transformer.layers.{i}"
            h_norm = _rms_norm(x, self._norms_f32[f"{pfx}.attention_norm.weight"], 1e-5)

            q, k, v = self._linear_qkv(
                [f"{pfx}.attention.q_proj.weight", f"{pfx}.attention.k_proj.weight", f"{pfx}.attention.v_proj.weight"],
                h_norm,
                use_npu=run_npu,
            )

            q = q.view(off, H_v, D_hv).transpose(0, 1)  # [H_v, N_p, D_hv]
            k = k.view(off, H_v, D_hv).transpose(0, 1)
            v = v.view(off, H_v, D_hv).transpose(0, 1)

            q = _apply_rotary(q, cos_b, sin_b)
            k = _apply_rotary(k, cos_b, sin_b)

            if len(spans) == 1:
                attn_out = F.scaled_dot_product_attention(
                    q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=False, scale=scale_v
                )[0]
            else:
                chunks = []
                for s0, s1 in spans:
                    c = F.scaled_dot_product_attention(
                        q[:, s0:s1].unsqueeze(0), k[:, s0:s1].unsqueeze(0), v[:, s0:s1].unsqueeze(0),
                        is_causal=False, scale=scale_v,
                    )[0]
                    chunks.append(c)
                attn_out = torch.cat(chunks, dim=1)

            attn_flat = attn_out.transpose(0, 1).contiguous().view(off, self.vis_hidden)
            o_out = self._linear(f"{pfx}.attention.o_proj.weight", attn_flat, use_npu=run_npu)
            x = x + o_out

            ff_norm = _rms_norm(x, self._norms_f32[f"{pfx}.ffn_norm.weight"], 1e-5)
            glu_out = self._swiglu(
                f"{pfx}.feed_forward.gate_proj.weight",
                f"{pfx}.feed_forward.up_proj.weight",
                ff_norm,
                use_npu=run_npu,
            )
            ff_out = self._linear(f"{pfx}.feed_forward.down_proj.weight", glu_out, use_npu=run_npu)
            x = x + ff_out

            if active_hooks is not None:
                x = active_hooks.emit(SliceSite("vision", i, 0, "vision_resid_post"), x.to(torch.bfloat16)).float()

        # 3. Mistral3MultiModalProjector on AMD XDNA2
        x = _rms_norm(x, self._norms_f32["multi_modal_projector.norm.weight"], self.rms_eps)

        merged_list: List[torch.Tensor] = []
        sm = self.spatial_merge_size
        for (hp, wp), (s0, s1) in zip(patch_grids, spans):
            grid = x[s0:s1].view(hp, wp, self.vis_hidden).permute(2, 0, 1).unsqueeze(0)
            unfolded = F.unfold(grid, kernel_size=sm, stride=sm)
            merged_list.append(unfolded.view(self.vis_hidden * sm * sm, -1).T.contiguous())
        merged = torch.cat(merged_list, dim=0)  # [N_merged, 4*D_v]

        merged = self._linear("multi_modal_projector.patch_merger.merging_layer.weight", merged, use_npu=run_npu)
        proj = self._linear("multi_modal_projector.linear_1.weight", merged, use_npu=run_npu)
        proj = F.gelu(proj)
        proj = self._linear("multi_modal_projector.linear_2.weight", proj, use_npu=run_npu)

        if active_hooks is not None:
            proj = active_hooks.emit(SliceSite("projector", self.vis_layers, 0, "mm_projector_out"), proj.to(torch.bfloat16)).float()
        return proj

    def _run_text_packed(
        self,
        embeds_list: Sequence[torch.Tensor],
        use_npu: bool,
        hooks: Optional[DeliHookBus] = None,
    ) -> List[torch.Tensor]:
        """Run bidirectional Ministral3Model over 1+ sequences packed end-to-end (zero pad waste)."""
        active_hooks = None if (self.fast_mode and hooks is None) else hooks
        lengths = [int(e.shape[0]) for e in embeds_list]
        M = sum(lengths)
        x = torch.cat(embeds_list, dim=0)  # [M, D]

        pos_ids = torch.cat([torch.arange(L, dtype=torch.long) for L in lengths], dim=0)
        freqs = pos_ids.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * self.rope_attn_scaling).unsqueeze(0)  # [1, M, Dh]
        sin = (emb.sin() * self.rope_attn_scaling).unsqueeze(0)
        l4_scale = get_llama_4_attn_scale(pos_ids, self.llama4_beta, self.llama4_orig_max).view(1, M, 1)

        spans: List[Tuple[int, int]] = []
        off = 0
        for L in lengths:
            spans.append((off, off + L))
            off += L

        H, Hkv, Dh = self.num_heads, self.num_kv_heads, self.head_dim
        scale = Dh ** -0.5

        for i in range(self.num_layers):
            pfx = f"language_model.layers.{i}"
            h_norm = _rms_norm(x, self._norms_f32[f"{pfx}.input_layernorm.weight"], self.rms_eps)

            q, k, v = self._linear_qkv(
                [f"{pfx}.self_attn.q_proj.weight", f"{pfx}.self_attn.k_proj.weight", f"{pfx}.self_attn.v_proj.weight"],
                h_norm,
                use_npu=use_npu,
            )

            q = q.view(M, H, Dh).transpose(0, 1)  # [H, M, Dh]
            k = k.view(M, Hkv, Dh).transpose(0, 1)
            v = v.view(M, Hkv, Dh).transpose(0, 1)

            q = _apply_rotary(q, cos, sin) * l4_scale
            k = _apply_rotary(k, cos, sin)

            if self.kv_groups > 1:
                k_exp = k.unsqueeze(1).expand(Hkv, self.kv_groups, M, Dh).reshape(H, M, Dh)
                v_exp = v.unsqueeze(1).expand(Hkv, self.kv_groups, M, Dh).reshape(H, M, Dh)
            else:
                k_exp, v_exp = k, v

            if len(spans) == 1:
                attn_out = F.scaled_dot_product_attention(
                    q.unsqueeze(0), k_exp.unsqueeze(0), v_exp.unsqueeze(0),
                    is_causal=self.is_causal, scale=scale,
                )[0]
            else:
                chunks = []
                for s0, s1 in spans:
                    c = F.scaled_dot_product_attention(
                        q[:, s0:s1].unsqueeze(0), k_exp[:, s0:s1].unsqueeze(0), v_exp[:, s0:s1].unsqueeze(0),
                        is_causal=self.is_causal, scale=scale,
                    )[0]
                    chunks.append(c)
                attn_out = torch.cat(chunks, dim=1)

            attn_flat = attn_out.transpose(0, 1).contiguous().view(M, self.q_dim)
            o_out = self._linear(f"{pfx}.self_attn.o_proj.weight", attn_flat, use_npu=use_npu)
            x = x + o_out

            mlp_norm = _rms_norm(x, self._norms_f32[f"{pfx}.post_attention_layernorm.weight"], self.rms_eps)
            glu_out = self._swiglu(
                f"{pfx}.mlp.gate_proj.weight",
                f"{pfx}.mlp.up_proj.weight",
                mlp_norm,
                use_npu=use_npu,
            )
            mlp_out = self._linear(f"{pfx}.mlp.down_proj.weight", glu_out, use_npu=use_npu)
            x = x + mlp_out

            if active_hooks is not None:
                x = active_hooks.emit(SliceSite("layer", i, 0, "resid_post"), x.to(torch.bfloat16)).float()

        x = _rms_norm(x, self._norms_f32["language_model.norm.weight"], self.rms_eps)
        if active_hooks is not None:
            x = active_hooks.emit(SliceSite("final", self.num_layers, 0, "final_norm"), x.to(torch.bfloat16)).float()

        # Mean pool per sequence
        return [x[s0:s1].mean(dim=0) for s0, s1 in spans]

    def _embed_ids(self, ids_1d: torch.Tensor) -> torch.Tensor:
        if hasattr(self.store, "embed"):
            return self.store.embed(ids_1d).float()
        return self.store.embed_lookup(ids_1d).float()

    def forward_raw(
        self,
        input_ids: torch.Tensor,
        pixel_values_list: Optional[Sequence[torch.Tensor]] = None,
        image_sizes: Optional[Sequence[Tuple[int, int]]] = None,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> torch.Tensor:
        """Single-example forward returning [1, D] unnormalized mean-pooled embedding (for exact parity tests)."""
        run_npu = self.use_npu if use_npu is None else use_npu
        ids_1d = input_ids.reshape(-1)
        emb = self._embed_ids(ids_1d)  # [S, D]
        if pixel_values_list:
            assert image_sizes is not None
            img_feats = self.encode_images(pixel_values_list, image_sizes, use_npu=run_npu, hooks=hooks)
            mask = ids_1d == self.image_token_id
            if int(mask.sum().item()) != img_feats.shape[0]:
                raise ValueError(
                    f"Image token count ({int(mask.sum().item())}) != projected image features ({img_feats.shape[0]})"
                )
            emb = emb.clone()
            emb[mask] = img_feats
        pooled = self._run_text_packed([emb], use_npu=run_npu, hooks=hooks)[0]
        return pooled.unsqueeze(0)

    def embed(
        self,
        inputs: Union[str, Mapping[str, Any], Sequence[Union[str, Mapping[str, Any]]]],
        prefix: Optional[str] = None,
        dimensions: Optional[int] = None,
        normalize: bool = True,
        max_length: int = 32768,
        max_packed_tokens: int = 512,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> Tuple[torch.Tensor, Nemotron35EmbedStats]:
        """Embed text, images, or combined image+text documents on AMD XDNA2 NPU.

        Each item in `inputs` may be:
          - `str`: text-only input
          - `dict`: `{"text": "...", "image": PIL/path/url}` or `{"text": "...", "images": [...]}`
        """
        if self.preprocessor is None:
            raise RuntimeError("No tokenizer.json found in model_dir; use forward_raw() directly.")
        run_npu = self.use_npu if use_npu is None else use_npu
        if isinstance(inputs, (str, Mapping)):
            items: List[Any] = [inputs]
        else:
            items = list(inputs)

        t0 = time.perf_counter()
        st0 = self.backend.stats() if (run_npu and self.backend is not None) else None

        # 1. Preprocess & tokenize all items; run vision tower for any multimodal items
        prepared_embeds: List[torch.Tensor] = []
        total_tokens = 0
        num_images = 0
        vision_patches = 0
        vision_s = 0.0

        for item in items:
            if isinstance(item, str):
                text_val: Optional[str] = item
                imgs: List[Any] = []
            elif isinstance(item, Mapping):
                text_val = item.get("text")
                if "images" in item and item["images"] is not None:
                    imgs = list(item["images"])
                elif "image" in item and item["image"] is not None:
                    imgs = [item["image"]]
                else:
                    imgs = []
            else:
                text_val = str(item)
                imgs = []

            ids, pv_list, sz_list = self.preprocessor.format_and_tokenize(
                text=text_val, images=imgs, prefix=prefix, max_length=max_length
            )
            ids_t = torch.tensor(ids, dtype=torch.long)
            total_tokens += len(ids)
            emb = self._embed_ids(ids_t)

            if pv_list:
                tv0 = time.perf_counter()
                img_feats = self.encode_images(pv_list, sz_list, use_npu=run_npu, hooks=hooks)
                vision_s += time.perf_counter() - tv0
                num_images += len(pv_list)
                vision_patches += sum((h // self.patch_size) * (w // self.patch_size) for h, w in sz_list)
                mask = ids_t == self.image_token_id
                if int(mask.sum().item()) != img_feats.shape[0]:
                    raise ValueError(
                        f"Image token count ({int(mask.sum().item())}) != projected features ({img_feats.shape[0]})"
                    )
                emb = emb.clone()
                emb[mask] = img_feats

            prepared_embeds.append(emb)

        # 2. Pack short sequences into <= max_packed_tokens chunks; run long sequences individually (512-tiled)
        tt0 = time.perf_counter()
        out_vecs: List[Optional[torch.Tensor]] = [None] * len(items)
        cur_batch: List[Tuple[int, torch.Tensor]] = []
        cur_len = 0
        packed_chunks = 0

        def _flush() -> None:
            nonlocal cur_batch, cur_len, packed_chunks
            if not cur_batch:
                return
            vecs = self._run_text_packed([e for _, e in cur_batch], use_npu=run_npu, hooks=hooks)
            for (orig_idx, _), v in zip(cur_batch, vecs):
                out_vecs[orig_idx] = v
            packed_chunks += 1
            cur_batch = []
            cur_len = 0

        for idx, emb in enumerate(prepared_embeds):
            L = int(emb.shape[0])
            if L > max_packed_tokens:
                _flush()
                out_vecs[idx] = self._run_text_packed([emb], use_npu=run_npu, hooks=hooks)[0]
                packed_chunks += 1
            else:
                if cur_len + L > max_packed_tokens:
                    _flush()
                cur_batch.append((idx, emb))
                cur_len += L
        _flush()
        text_s = time.perf_counter() - tt0

        mat = torch.stack([v for v in out_vecs if v is not None], dim=0)  # [N, D]
        if dimensions is not None:
            if not (1 <= dimensions <= self.hidden_size):
                raise ValueError(f"dimensions must be in [1, {self.hidden_size}], got {dimensions}")
            mat = mat[:, :dimensions]
        if normalize:
            mat = F.normalize(mat.float(), p=2, dim=-1)

        elapsed_s = time.perf_counter() - t0
        npu_ops = 0
        if st0 is not None and self.backend is not None:
            st1 = self.backend.stats()
            npu_ops = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])

        stats = Nemotron35EmbedStats(
            num_inputs=len(items),
            num_images=num_images,
            total_tokens=total_tokens,
            vision_patches=vision_patches,
            packed_chunks=packed_chunks,
            dim=int(mat.shape[-1]),
            elapsed_s=elapsed_s,
            vision_s=vision_s,
            text_s=text_s,
            npu_dispatches=npu_ops,
        )
        return mat, stats

    def embed_queries(
        self,
        queries: Union[str, Sequence[str]],
        dimensions: Optional[int] = None,
        normalize: bool = True,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Nemotron35EmbedStats]:
        return self.embed(queries, prefix="query:", dimensions=dimensions, normalize=normalize, **kwargs)

    def embed_documents(
        self,
        documents: Union[str, Mapping[str, Any], Sequence[Union[str, Mapping[str, Any]]]],
        dimensions: Optional[int] = None,
        normalize: bool = True,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Nemotron35EmbedStats]:
        return self.embed(documents, prefix="passage:", dimensions=dimensions, normalize=normalize, **kwargs)
