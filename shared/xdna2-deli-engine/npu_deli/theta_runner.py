"""AMD XDNA2 Deli-Sliced NPU Runner & Weight-Space Pipeline for Theta (200M / 1B / 3B).

Runs weightspacelabs/theta-200M, weightspacelabs/theta-1B, and weightspacelabs/theta-3B
(conditional VAE weight-space foundation models: encoder + decoder non-causal Transformers over
2048-token weight windows with QK-RMSNorm, exact GELU, sinusoidal+LAPE position mixing, and
decoder DiT adaLN-Zero description conditioning) directly on AMD Ryzen AI XDNA2 (aie2p, 32 cores)
from system RAM with 0 MiB discrete GPU VRAM:
  - Every Theta variant is natively 512-aligned across ALL heavy Transformer/mix/LAPE matrices:
      * theta-200M: d_model=1024 (2x512), 8 enc + 8 dec layers, 8 heads x 128 (~0.14 GB Q4_1)
      * theta-1B:   d_model=1536 (3x512), 16 enc + 16 dec layers, 12 heads x 128 (~0.62 GB Q4_1)
      * theta-3B:   d_model=3072 (6x512), 14 enc + 14 dec layers, 24 heads x 128 (~2.15 GB Q4_1)
  - Every weight window is S=2048 tokens (4 x 512-row tiles), hitting 100% peak AIE2P tile
    utilization on mm_rtm2_glu.xclbin with zero padding!
  - Compact IO / AdaLN / ConditionEmbedder / NormalGaussianSampler layers remain exact FP32 in
    scalars.pt for high-fidelity neural-network weight reconstruction.
  - Self-contained WeightSpace pipeline (ThetaTokenizer, windowing, optional LAPEStore, plus
    direct local Qwen3EmbeddingNPURunner LAPE & description conditioning on the same XDNA2 NPU —
    zero CUDA, zero diffusers, zero HF Inference API token required!).
"""
from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.weights import DeliWeightStore
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


THETA_LAYER_PROMPT = (
    "Instruct: Represent the functional role of this PyTorch parameter tensor "
    "in its neural network (e.g. convolution weight, normalization bias, "
    "running statistic, attention projection, classifier) and its position in "
    "the architecture. Framework-specific wrapper names, naming-style "
    "differences and numeric indices are unimportant.\nQuery:"
)
PACK_MAX_ROW_WIDTH = 2


def theta_layer_string(key: str, shape: Tuple[int, ...]) -> str:
    return f"name: {key}, shape: {shape}"


def _rms_norm_f32(x: torch.Tensor, weight_f32: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * weight_f32


def _normalize_signal(vector: torch.Tensor, dim: int, label: str) -> torch.Tensor:
    if not isinstance(vector, torch.Tensor) or vector.ndim != 1:
        raise ValueError(f"{label}: expected a 1D tensor")
    if not torch.isfinite(vector).all() or vector.numel() < dim:
        raise ValueError(f"{label}: expected at least {dim} finite values")
    prefix = vector[:dim].float()
    norm = prefix.norm()
    if not torch.isfinite(norm) or (norm == 0 and bool(vector.any())):
        raise ValueError(f"{label}: expected a finite positive norm")
    if norm > 0:
        prefix = prefix / norm
    return prefix


def prepare_theta_description(vector: torch.Tensor, dim: int = 512) -> torch.Tensor:
    return _normalize_signal(vector, dim, "Invalid description signal")


def prepare_theta_lape(vector: torch.Tensor, dim: int = 512) -> torch.Tensor:
    return _normalize_signal(vector, dim, "Invalid LAPE embedding").half()


# ============================================================================
# Self-Contained Theta Weight Tokenizer & Windowing (100% parity with upstream)
# ============================================================================

@dataclass
class ThetaWindow:
    tokens: torch.Tensor
    mask: torch.Tensor
    pos: torch.Tensor
    signals: Dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class ThetaEncodedModel:
    latents: List[torch.Tensor]
    state_dict: Dict[str, torch.Tensor]
    elapsed_s: float = 0.0
    npu_dispatches: int = 0


@dataclass
class ThetaDecodedModel:
    state_dict: Dict[str, torch.Tensor]
    elapsed_s: float = 0.0
    npu_dispatches: int = 0


class ThetaTokenizer:
    """Convert PyTorch state dicts to/from Theta's 256-dim mixed weight-token representation."""

    tokensize = 256
    position_names = ("layer", "row", "col")

    def position_column(self, name: str) -> int:
        return self.position_names.index(name)

    def tokenize(self, statedict: Mapping[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flattened = self._flatten(statedict)
        if not flattened:
            raise ValueError("state dict produced no flattened weights; contains no nonempty floating tensors")
        layers = self._slice_layers(flattened)
        tokens, masks, structures = zip(*layers)
        return (
            torch.cat(tokens, dim=0),
            torch.cat(masks, dim=0),
            torch.cat(structures, dim=0)[..., 1:],
        )

    def detokenize(
        self,
        tokens_input: torch.Tensor,
        mask: torch.Tensor,
        position: torch.Tensor,
        reference_statedict: Mapping[str, Any],
    ) -> Dict[str, Any]:
        structure = torch.cat(
            [st for _, _, st in self._slice_layers(self._flatten(reference_statedict))],
            dim=0,
        )
        valid = mask.any(dim=-1)
        tokens_input, mask = tokens_input[valid], mask[valid]
        if not torch.equal(position[valid], structure[..., 1:]):
            raise ValueError("positions do not follow the reference state dict's (global, layer, row, col) token order")
        flattened = self._unslice(tokens_input, mask, structure)
        return self._rebuild_state_dict(flattened, reference_statedict)

    @staticmethod
    def _flatten(statedict: Mapping[str, Any]) -> List[torch.Tensor]:
        return [
            tensor.reshape(1 if tensor.ndim <= 1 else tensor.shape[0], -1)
            for tensor in statedict.values()
            if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()
        ]

    def _slice_layers(self, flattened: List[torch.Tensor]) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        layers = []
        global_token_idx = 0
        for layer_idx, w in enumerate(flattened):
            if w.dim() != 2:
                raise ValueError(f"Expected 2D tensor, got {w.shape}")
            slice_fn = self._slice_packed if w.shape[1] <= PACK_MAX_ROW_WIDTH else self._slice_wide
            tokens, mask, structure = slice_fn(w, layer_idx, global_token_idx)
            global_token_idx += tokens.shape[0]
            layers.append((tokens, mask, structure))
        return layers

    def _slice_wide(self, w: torch.Tensor, layer_idx: int, global_token_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        channels, features = w.shape
        tokens_per_channel = math.ceil(features / self.tokensize)
        padded_width = tokens_per_channel * self.tokensize
        padded = F.pad(w.cpu(), (0, padded_width - features))
        tokens = padded.view(-1, self.tokensize).to(dtype=torch.float32)

        mask = torch.zeros((channels, padded_width), dtype=torch.bool)
        mask[:, :features] = True
        mask = mask.view(-1, self.tokensize)

        n_tokens = channels * tokens_per_channel
        channel = torch.arange(channels, dtype=torch.int32).repeat_interleave(tokens_per_channel)
        structure = torch.stack(
            [
                torch.arange(global_token_idx, global_token_idx + n_tokens, dtype=torch.int32),
                channel.new_full((n_tokens,), layer_idx),
                channel,
                torch.arange(tokens_per_channel, dtype=torch.int32).repeat(channels),
            ],
            dim=1,
        )
        return tokens, mask, structure

    def _slice_packed(self, w: torch.Tensor, layer_idx: int, global_token_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = w.cpu().reshape(-1)
        numel = flat.numel()
        n_tokens = math.ceil(numel / self.tokensize)
        tokens = F.pad(flat, (0, n_tokens * self.tokensize - numel)).reshape(n_tokens, self.tokensize).to(dtype=torch.float32)
        mask = torch.zeros(n_tokens * self.tokensize, dtype=torch.bool)
        mask[:numel] = True
        mask = mask.view(n_tokens, self.tokensize)
        structure = torch.tensor(
            [[global_token_idx + t, layer_idx, t, 0] for t in range(n_tokens)],
            dtype=torch.int32,
        )
        return tokens, mask, structure

    def _unslice(self, tokens_input: torch.Tensor, mask: torch.Tensor, structure: torch.Tensor) -> List[torch.Tensor]:
        layer = structure[:, 1]
        return [
            self._unslice_layer(
                tokens_input[layer == layer_idx],
                mask[layer == layer_idx],
                structure[layer == layer_idx],
            )
            for layer_idx in range(int(layer.max().item()) + 1)
        ]

    @staticmethod
    def _unslice_layer(tokens: torch.Tensor, mask: torch.Tensor, structure: torch.Tensor) -> torch.Tensor:
        order = torch.arange(structure.shape[0])
        for column in reversed(range(structure.shape[1])):
            order = order[torch.argsort(structure[order, column], stable=True)]
        return tokens[order].flatten()[mask[order].flatten()]

    @staticmethod
    def _rebuild_state_dict(flattened: List[torch.Tensor], reference_statedict: Mapping[str, Any]) -> Dict[str, Any]:
        checkpoint = deepcopy(dict(reference_statedict))
        keys = [
            key
            for key, tensor in reference_statedict.items()
            if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()
        ]
        for key, values in zip(keys, flattened, strict=True):
            reference = reference_statedict[key]
            checkpoint[key] = values.reshape(reference.shape).to(reference.dtype)
        return checkpoint


def _pad_positions(pos: torch.Tensor, pad: int, position_names: Tuple[str, ...]) -> torch.Tensor:
    steps_by_name = {"layer": 0, "row": 1, "col": 0}
    step = torch.tensor([steps_by_name[name] for name in position_names], dtype=pos.dtype)
    keep = step.new_tensor([name != "col" for name in position_names])
    offsets = torch.arange(1, pad + 1, dtype=pos.dtype).unsqueeze(1)
    return pos[-1] * keep + step * offsets


def make_theta_windows(state_dict: Mapping[str, Any], tokenizer: ThetaTokenizer, window_size: int = 2048) -> List[ThetaWindow]:
    tokens, mask, positions = tokenizer.tokenize(state_dict)
    windows: List[ThetaWindow] = []
    for start in range(0, tokens.shape[0], window_size):
        w = ThetaWindow(tokens[start : start + window_size], mask[start : start + window_size], positions[start : start + window_size])
        pad = window_size - w.tokens.shape[0]
        if pad:
            w = ThetaWindow(
                tokens=torch.cat([w.tokens, torch.zeros(pad, tokenizer.tokensize, dtype=w.tokens.dtype)]),
                mask=torch.cat([w.mask, torch.zeros(pad, tokenizer.tokensize, dtype=torch.bool)]),
                pos=torch.cat([w.pos, _pad_positions(w.pos, pad, tokenizer.position_names)]),
            )
        windows.append(w)
    return windows


def stitch_theta_windows(windows: List[ThetaWindow]) -> ThetaWindow:
    if not windows:
        raise ValueError("Cannot stitch an empty list of windows")
    stitched = ThetaWindow(
        tokens=torch.cat([w.tokens for w in windows]),
        mask=torch.cat([w.mask for w in windows]),
        pos=torch.cat([w.pos for w in windows]),
    )
    valid = stitched.mask.any(dim=-1)
    return replace(stitched, tokens=stitched.tokens[valid], mask=stitched.mask[valid], pos=stitched.pos[valid])


def attach_theta_signals(
    windows: List[ThetaWindow],
    description: torch.Tensor,
    lape: Mapping[str, torch.Tensor],
    state_dict: Mapping[str, Any],
    tokenizer: ThetaTokenizer,
    signal_dim: int = 512,
) -> None:
    desc_vec = prepare_theta_description(description, signal_dim)
    vectors = {key: prepare_theta_lape(vec, signal_dim) for key, vec in lape.items()}
    layer_keys = [
        key for key, value in state_dict.items() if torch.is_tensor(value) and value.is_floating_point() and value.numel()
    ]
    for window in windows:
        window.signals["description"] = desc_vec.unsqueeze(0)  # compact [1, 512] -> mathematically identical to expand(2048)
        token_layers = window.pos[..., tokenizer.position_column("layer")].long()
        indices, inverse = token_layers.unique(return_inverse=True)
        keys = [layer_keys[index] for index in indices.tolist()]
        missing = sorted(set(keys) - vectors.keys())
        if missing:
            raise ValueError(f"Missing LAPE vectors for state-dict keys: {missing[:5]}")
        window.signals["lape"] = torch.stack([vectors[key] for key in keys])[inverse]


class ThetaLAPEStore:
    """Optional lazily loaded bundled LAPE store (preprocessing/lape.safetensors)."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)

    @cached_property
    def index(self) -> Dict[str, int]:
        rows = json.loads((self.directory / "lape_index.json").read_text(encoding="utf-8"))
        return {text: row for row, text in enumerate(rows)}

    @cached_property
    def embeddings(self) -> torch.Tensor:
        from safetensors.torch import load_file

        return load_file(str(self.directory / "lape.safetensors"))["embeddings"]

    def lookup(self, strings: Sequence[str]) -> Dict[str, torch.Tensor]:
        present = [t for t in strings if t in self.index]
        if not present:
            return {}
        rows = torch.tensor([self.index[t] for t in present])
        return dict(zip(present, self.embeddings[rows].unbind(), strict=True))


# ============================================================================
# Theta AMD XDNA2 NPU Runner (Encoder + Decoder + WeightSpace Pipeline)
# ============================================================================

class ThetaNPURunner:
    """AMD XDNA2 Deli-Sliced NPU Runner for Theta-200M / Theta-1B / Theta-3B weight-space VAE."""

    def __init__(
        self,
        model_dir: Path | str,
        backend: Optional[Xdna2DeliBackend] = None,
        use_npu: bool = True,
        fast_mode: bool = True,
        stream_layers: bool = False,
        lape_store_dir: Optional[Path | str] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.use_npu = use_npu and (backend is not None)
        self.fast_mode = fast_mode
        if self.fast_mode:
            configure_low_cpu_host(1)

        self.store = DeliWeightStore(
            self.model_dir,
            backend=backend if self.use_npu else None,
            preload_npu_bos=self.use_npu and not stream_layers,
            stream_layers=stream_layers,
        )
        cfg = self.store.config
        self.d_model = int(cfg["d_model"])
        self.num_layers = int(cfg["num_layers"])
        self.n_head = self.d_model // 128
        self.head_dim = 128
        self.input_dim = 256
        self.latent_dim = 128
        self.condition_dim = 128
        self.signal_dim = 512
        self.window_size = 2048
        self.pos_columns = [1, 2]
        self.attn_scaling = self.head_dim ** -0.5

        sc = self.store.scalars
        self.tokenizer = ThetaTokenizer()

        # Optional bundled LAPE store
        lape_dir = Path(lape_store_dir) if lape_store_dir is not None else (self.model_dir / "preprocessing")
        self.lape_store: Optional[ThetaLAPEStore] = (
            ThetaLAPEStore(lape_dir)
            if (lape_dir / "lape_index.json").is_file() and (lape_dir / "lape.safetensors").is_file()
            else None
        )

        # Learned null description signal
        self._null_desc = sc["autoencoder.conditioning_dropout.nulls.description"].float().contiguous()

        # Decoder ConditionEmbedder (description: 512 -> 128 -> SiLU -> 128 -> LayerNorm(128))
        cb = "autoencoder.signal_modules.decoder.adaln.description.bottleneck"
        self._cond_w0 = sc[f"{cb}.0.weight"].float().contiguous()
        self._cond_b0 = sc[f"{cb}.0.bias"].float().contiguous()
        self._cond_w2 = sc[f"{cb}.2.weight"].float().contiguous()
        self._cond_b2 = sc[f"{cb}.2.bias"].float().contiguous()
        self._cond_ln_w = sc[f"{cb}.3.weight"].float().contiguous()
        self._cond_ln_b = sc[f"{cb}.3.bias"].float().contiguous()

        # Encoder & Decoder compact IO, position div_term, LAPE biases, mix biases
        self._enc_in_w = sc["autoencoder.encoder.input_layer.weight"].float().contiguous()
        self._enc_out_w = sc["autoencoder.encoder.output_layer.weight"].float().contiguous()
        self._enc_out_b = sc["autoencoder.encoder.output_layer.bias"].float().contiguous()
        self._enc_div = sc["autoencoder.encoder.position_embedding.div_term"].float().contiguous()
        self._enc_mix_b = sc["autoencoder.encoder.position_embedding.mix.bias"].float().contiguous()
        self._enc_lape_b = sc["autoencoder.signal_modules.encoder.position_encoding_concat.lape.bias"].float().contiguous()
        self._enc_mix_w_name = "autoencoder.encoder.position_embedding.mix.weight"
        self._enc_lape_w_name = "autoencoder.signal_modules.encoder.position_encoding_concat.lape.weight"

        self._dec_in_w = sc["autoencoder.decoder.input_layer.weight"].float().contiguous()
        self._dec_out_w = sc["autoencoder.decoder.output_layer.weight"].float().contiguous()
        self._dec_out_b = sc["autoencoder.decoder.output_layer.bias"].float().contiguous()
        self._dec_div = sc["autoencoder.decoder.position_embedding.div_term"].float().contiguous()
        self._dec_mix_b = sc["autoencoder.decoder.position_embedding.mix.bias"].float().contiguous()
        self._dec_lape_b = sc["autoencoder.signal_modules.decoder.position_encoding_concat.lape.bias"].float().contiguous()
        self._dec_mix_w_name = "autoencoder.decoder.position_embedding.mix.weight"
        self._dec_lape_w_name = "autoencoder.signal_modules.decoder.position_encoding_concat.lape.weight"

        self._dec_final_ada_w = sc["autoencoder.decoder.transformer.final_adaln.linear.weight"].float().contiguous()
        self._dec_final_ada_b = sc["autoencoder.decoder.transformer.final_adaln.linear.bias"].float().contiguous()

        # NormalGaussianSampler posterior mean
        self._sampler_mean_w = sc["autoencoder.sampler.fc_mean.weight"].float().contiguous()
        self._sampler_mean_b = sc["autoencoder.sampler.fc_mean.bias"].float().contiguous()

        # Per-layer weights for encoder & decoder
        self._enc_layers: List[Dict[str, Any]] = []
        self._dec_layers: List[Dict[str, Any]] = []
        for i in range(self.num_layers):
            ep = f"autoencoder.encoder.transformer.transformer.{i}"
            self._enc_layers.append(
                {
                    "ln1_w": sc[f"{ep}.ln_1.weight"].float().contiguous(),
                    "ln2_w": sc[f"{ep}.ln_2.weight"].float().contiguous(),
                    "q_norm_w": sc[f"{ep}.attn.q_norm.weight"].float().contiguous(),
                    "k_norm_w": sc[f"{ep}.attn.k_norm.weight"].float().contiguous(),
                    "c_attn": f"{ep}.attn.c_attn.weight",
                    "c_proj": f"{ep}.attn.c_proj.weight",
                    "mlp_fc": f"{ep}.mlp.c_fc.weight",
                    "mlp_proj": f"{ep}.mlp.c_proj.weight",
                }
            )
            dp = f"autoencoder.decoder.transformer.transformer.{i}"
            self._dec_layers.append(
                {
                    "ada_w": sc[f"{dp}.adaln.linear.weight"].float().contiguous(),
                    "ada_b": sc[f"{dp}.adaln.linear.bias"].float().contiguous(),
                    "q_norm_w": sc[f"{dp}.attn.q_norm.weight"].float().contiguous(),
                    "k_norm_w": sc[f"{dp}.attn.k_norm.weight"].float().contiguous(),
                    "c_attn": f"{dp}.attn.c_attn.weight",
                    "c_proj": f"{dp}.attn.c_proj.weight",
                    "mlp_fc": f"{dp}.mlp.c_fc.weight",
                    "mlp_proj": f"{dp}.mlp.c_proj.weight",
                }
            )

    def _embed_description(self, description: torch.Tensor) -> torch.Tensor:
        """Apply LearnedNullSignals + ConditionEmbedder -> [B, 1 or T, 128]."""
        sig = description.float()
        if sig.ndim == 2:
            sig = sig.unsqueeze(1)  # [B, 1, 512]
        elif sig.ndim == 3 and sig.shape[1] > 1:
            # Collapse identical per-token description [B, 2048, 512] -> [B, 1, 512] (exact!)
            if bool((sig == sig[:, :1, :]).all()):
                sig = sig[:, :1, :]
        B = sig.shape[0]
        is_null = (sig == 0).all(dim=tuple(range(1, sig.ndim))).reshape(B, 1, 1)
        sig = torch.where(is_null, self._null_desc.view(1, 1, -1), sig)
        h = F.silu(F.linear(sig, self._cond_w0, self._cond_b0))
        h = F.linear(h, self._cond_w2, self._cond_b2)
        return F.layer_norm(h, (self.condition_dim,), self._cond_ln_w, self._cond_ln_b, eps=1e-5)

    def _position_mix(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        div_term: torch.Tensor,
        lape_w_name: str,
        lape_b: torch.Tensor,
        mix_w_name: str,
        mix_b: torch.Tensor,
        *,
        use_npu: bool,
    ) -> torch.Tensor:
        """Exact ProjectedSinusoidalPositionEmbeddings with LAPE projection on AMD XDNA2 NPU."""
        lape_f = lape.float()
        if lape_f.ndim == 2:
            lape_f = lape_f.unsqueeze(1)
        lape_proj = self.store.linear(lape_f, lape_w_name, act_mode=0, use_npu=use_npu).float() + lape_b
        if lape_proj.shape[1] == 1 and x.shape[1] > 1:
            lape_proj = lape_proj.expand(-1, x.shape[1], -1)

        angles = pos[..., self.pos_columns].unsqueeze(-1).float() * div_term
        pos_emb = torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1).flatten(-2).flatten(-2)
        cat = torch.cat((lape_proj, pos_emb), dim=-1)
        mixed = self.store.linear(cat, mix_w_name, act_mode=0, use_npu=use_npu).float() + mix_b
        return x + mixed

    def _run_attention(
        self,
        h: torch.Tensor,
        layer: Dict[str, Any],
        *,
        use_npu: bool,
    ) -> torch.Tensor:
        B, T, C = h.shape
        qkv = self.store.linear(h, layer["c_attn"], act_mode=0, use_npu=use_npu).float()
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = _rms_norm_f32(q, layer["q_norm_w"], eps=1e-6)
        k = _rms_norm_f32(k, layer["k_norm_w"], eps=1e-6)

        # Native PyTorch tiled C++ SDPA (zero large score-matrix allocation, exact FP32 math)
        y = F.scaled_dot_product_attention(q, k, v, scale=self.attn_scaling)
        y_2d = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.store.linear(y_2d, layer["c_proj"], act_mode=0, use_npu=use_npu).float()

    def _run_mlp(self, h: torch.Tensor, layer: Dict[str, Any], *, use_npu: bool) -> torch.Tensor:
        up = self.store.linear(h, layer["mlp_fc"], act_mode=0, use_npu=use_npu).float()
        up = F.gelu(up, approximate="none")
        return self.store.linear(up, layer["mlp_proj"], act_mode=0, use_npu=use_npu).float()

    @torch.no_grad()
    def encode_windows(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        lape: torch.Tensor,
        *,
        batch_size: int = 1,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> torch.Tensor:
        """Encode weight windows [N, 2048, 256] -> posterior mean latents [N, 2048, 128] on AMD XDNA2 NPU."""
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        outs: List[torch.Tensor] = []

        for start in range(0, tokens.shape[0], batch_size):
            end = min(start + batch_size, tokens.shape[0])
            x = F.linear(tokens[start:end].float(), self._enc_in_w)
            x = self._position_mix(
                x,
                positions[start:end],
                lape[start:end],
                self._enc_div,
                self._enc_lape_w_name,
                self._enc_lape_b,
                self._enc_mix_w_name,
                self._enc_mix_b,
                use_npu=npu,
            )
            for i, layer in enumerate(self._enc_layers):
                if active_hooks is not None:
                    x = active_hooks.emit(SliceSite("encoder", i, 0, "resid_pre"), x.to(torch.bfloat16)).float()
                h1 = F.layer_norm(x, (self.d_model,), layer["ln1_w"], None, eps=1e-5)
                attn_out = self._run_attention(h1, layer, use_npu=npu)
                if active_hooks is not None:
                    attn_out = active_hooks.emit(SliceSite("encoder", i, 0, "attn_out"), attn_out.to(torch.bfloat16)).float()
                x = x + attn_out
                if active_hooks is not None:
                    x = active_hooks.emit(SliceSite("encoder", i, 0, "resid_mid"), x.to(torch.bfloat16)).float()
                h2 = F.layer_norm(x, (self.d_model,), layer["ln2_w"], None, eps=1e-5)
                mlp_out = self._run_mlp(h2, layer, use_npu=npu)
                if active_hooks is not None:
                    mlp_out = active_hooks.emit(SliceSite("encoder", i, 0, "mlp_out"), mlp_out.to(torch.bfloat16)).float()
                x = x + mlp_out
                if active_hooks is not None:
                    x = active_hooks.emit(SliceSite("encoder", i, 0, "resid_post"), x.to(torch.bfloat16)).float()

            z = F.linear(x, self._enc_out_w, self._enc_out_b)
            z = F.linear(z, self._sampler_mean_w, self._sampler_mean_b)
            outs.append(z)
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def decode_windows(
        self,
        latents: torch.Tensor,
        positions: torch.Tensor,
        lape: torch.Tensor,
        description: Optional[torch.Tensor] = None,
        *,
        batch_size: int = 1,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> torch.Tensor:
        """Decode latents [N, 2048, 128] -> reconstructed weight tokens [N, 2048, 256] on AMD XDNA2 NPU."""
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        N = latents.shape[0]
        if description is None:
            desc_all = torch.zeros((N, 1, self.signal_dim), dtype=torch.float32)
        else:
            desc_all = description.float()
            if desc_all.ndim == 1:
                desc_all = desc_all.view(1, 1, -1).expand(N, 1, -1)
            elif desc_all.ndim == 2:
                desc_all = desc_all.unsqueeze(1)

        outs: List[torch.Tensor] = []
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            cond = self._embed_description(desc_all[start:end])
            cond_act = F.silu(cond)

            x = F.linear(latents[start:end].float(), self._dec_in_w)
            x = self._position_mix(
                x,
                positions[start:end],
                lape[start:end],
                self._dec_div,
                self._dec_lape_w_name,
                self._dec_lape_b,
                self._dec_mix_w_name,
                self._dec_mix_b,
                use_npu=npu,
            )
            for i, layer in enumerate(self._dec_layers):
                if active_hooks is not None:
                    x = active_hooks.emit(SliceSite("decoder", i, 0, "resid_pre"), x.to(torch.bfloat16)).float()
                shift_1, scale_1, gate_1, shift_2, scale_2, gate_2 = F.linear(
                    cond_act, layer["ada_w"], layer["ada_b"]
                ).chunk(6, dim=-1)
                h1 = F.layer_norm(x, (self.d_model,), None, None, eps=1e-6) * (1.0 + scale_1) + shift_1
                attn_out = self._run_attention(h1, layer, use_npu=npu)
                if active_hooks is not None:
                    attn_out = active_hooks.emit(SliceSite("decoder", i, 0, "attn_out"), attn_out.to(torch.bfloat16)).float()
                x = x + gate_1 * attn_out
                if active_hooks is not None:
                    x = active_hooks.emit(SliceSite("decoder", i, 0, "resid_mid"), x.to(torch.bfloat16)).float()
                h2 = F.layer_norm(x, (self.d_model,), None, None, eps=1e-6) * (1.0 + scale_2) + shift_2
                mlp_out = self._run_mlp(h2, layer, use_npu=npu)
                if active_hooks is not None:
                    mlp_out = active_hooks.emit(SliceSite("decoder", i, 0, "mlp_out"), mlp_out.to(torch.bfloat16)).float()
                x = x + gate_2 * mlp_out
                if active_hooks is not None:
                    x = active_hooks.emit(SliceSite("decoder", i, 0, "resid_post"), x.to(torch.bfloat16)).float()

            shift_f, scale_f = F.linear(cond_act, self._dec_final_ada_w, self._dec_final_ada_b).chunk(2, dim=-1)
            x = F.layer_norm(x, (self.d_model,), None, None, eps=1e-6) * (1.0 + scale_f) + shift_f
            if active_hooks is not None:
                x = active_hooks.emit(SliceSite("decoder_final_norm", -1, 0, "final_norm"), x.to(torch.bfloat16)).float()
            outs.append(F.linear(x, self._dec_out_w, self._dec_out_b))
        return torch.cat(outs, dim=0)

    def _resolve_lape(
        self,
        state_dict: Mapping[str, torch.Tensor],
        lape: Optional[Mapping[str, torch.Tensor]] = None,
        qwen_embedder: Any = None,
    ) -> Dict[str, torch.Tensor]:
        strings = {
            k: theta_layer_string(k, tuple(v.shape))
            for k, v in state_dict.items()
            if torch.is_tensor(v) and v.is_floating_point() and v.numel()
        }
        vectors: Dict[str, torch.Tensor] = dict(lape) if lape is not None else {}
        missing_keys = [k for k in strings if k not in vectors]
        if missing_keys and self.lape_store is not None:
            found = self.lape_store.lookup([strings[k] for k in missing_keys])
            for k in list(missing_keys):
                if strings[k] in found:
                    vectors[k] = found[strings[k]]
            missing_keys = [k for k in strings if k not in vectors]
        if missing_keys and qwen_embedder is not None:
            sub_sd = {k: state_dict[k] for k in missing_keys}
            gen_lape, _ = qwen_embedder.embed_theta_lape(sub_sd, dim=self.signal_dim)
            vectors.update(gen_lape)
            missing_keys = [k for k in strings if k not in vectors]
        if missing_keys:
            raise ValueError(
                f"Missing LAPE embeddings for {len(missing_keys)} tensor(s) (first: {missing_keys[0]!r}). "
                "Pass `lape=`, load a bundled LAPE store, or pass `qwen_embedder=Qwen3EmbeddingNPURunner(...)`."
            )
        return vectors

    @torch.no_grad()
    def encode_model(
        self,
        input_model: nn.Module | Mapping[str, torch.Tensor],
        *,
        lape: Optional[Mapping[str, torch.Tensor]] = None,
        qwen_embedder: Any = None,
        batch_size: int = 1,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> ThetaEncodedModel:
        """Encode a PyTorch nn.Module or state_dict into Theta weight-space latents on AMD XDNA2 NPU."""
        t0 = time.perf_counter()
        st0 = self.store.backend.stats() if (self.store.backend is not None) else None
        sd = (
            {k: v.detach().cpu() for k, v in input_model.state_dict().items()}
            if isinstance(input_model, nn.Module)
            else {k: v.detach().cpu() for k, v in input_model.items()}
        )
        lape_vecs = self._resolve_lape(sd, lape=lape, qwen_embedder=qwen_embedder)
        windows = make_theta_windows(sd, self.tokenizer, window_size=self.window_size)
        attach_theta_signals(windows, torch.zeros(self.signal_dim), lape_vecs, sd, self.tokenizer, self.signal_dim)

        tok_b = torch.stack([w.tokens for w in windows], dim=0)
        pos_b = torch.stack([w.pos for w in windows], dim=0)
        lape_b = torch.stack([w.signals["lape"] for w in windows], dim=0)
        lat_b = self.encode_windows(tok_b, pos_b, lape_b, batch_size=batch_size, use_npu=use_npu, hooks=hooks)

        npu_ops = 0
        if st0 is not None and self.store.backend is not None:
            st1 = self.store.backend.stats()
            npu_ops = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])
        return ThetaEncodedModel(
            latents=list(lat_b.unbind(0)),
            state_dict=sd,
            elapsed_s=time.perf_counter() - t0,
            npu_dispatches=npu_ops,
        )

    @torch.no_grad()
    def decode_model(
        self,
        encoded: ThetaEncodedModel,
        *,
        lape: Optional[Mapping[str, torch.Tensor]] = None,
        description: Optional[torch.Tensor] = None,
        description_text: Optional[str] = None,
        qwen_embedder: Any = None,
        batch_size: int = 1,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> ThetaDecodedModel:
        """Decode Theta weight-space latents back into a reconstructed PyTorch state_dict on AMD XDNA2 NPU."""
        t0 = time.perf_counter()
        st0 = self.store.backend.stats() if (self.store.backend is not None) else None
        sd = encoded.state_dict
        lape_vecs = self._resolve_lape(sd, lape=lape, qwen_embedder=qwen_embedder)
        if description is None and description_text is not None:
            if qwen_embedder is None:
                raise ValueError("description_text requires qwen_embedder=Qwen3EmbeddingNPURunner(...)")
            desc_vec, _ = qwen_embedder.embed_theta_description(description_text, dim=self.signal_dim)
        else:
            desc_vec = torch.zeros(self.signal_dim) if description is None else description

        windows = make_theta_windows(sd, self.tokenizer, window_size=self.window_size)
        attach_theta_signals(windows, desc_vec, lape_vecs, sd, self.tokenizer, self.signal_dim)

        lat_b = torch.stack(encoded.latents, dim=0)
        pos_b = torch.stack([w.pos for w in windows], dim=0)
        lape_b = torch.stack([w.signals["lape"] for w in windows], dim=0)
        desc_b = torch.stack([w.signals["description"] for w in windows], dim=0)
        dec_b = self.decode_windows(lat_b, pos_b, lape_b, desc_b, batch_size=batch_size, use_npu=use_npu, hooks=hooks)

        out_windows = [
            ThetaWindow(tokens=val, mask=w.mask, pos=w.pos)
            for val, w in zip(dec_b.unbind(0), windows, strict=True)
        ]
        stitched = stitch_theta_windows(out_windows)
        recon_sd = self.tokenizer.detokenize(stitched.tokens, stitched.mask, stitched.pos, sd)

        npu_ops = 0
        if st0 is not None and self.store.backend is not None:
            st1 = self.store.backend.stats()
            npu_ops = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])
        return ThetaDecodedModel(
            state_dict=recon_sd,
            elapsed_s=time.perf_counter() - t0,
            npu_dispatches=npu_ops,
        )

    def close(self) -> None:
        self.store.close()
