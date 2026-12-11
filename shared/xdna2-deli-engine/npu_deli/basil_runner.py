"""AMD XDNA2 Deli-Sliced NPU Runner for Basil-1B & Basil-1B-TSD (Looped Block-Diffusion DiT).

Runs Rhine-AI/basil-1b and Rhine-AI/basil-1b-tsd directly on AMD Ryzen AI XDNA2 (aie2p, 32 cores)
from system RAM with 0 MiB discrete GPU VRAM:
  - 14 physical DDiT layers -> 29 executed steps per forward pass:
      2 prelude (0..1) + 5 looped core (2..6) x 4 loops (elastic) + 7 coda (7..13)
  - All 58 heavy linear projections (attn_qkv, attn_out, mlp.0, mlp.2, loop_write.proj, output)
    are natively 512-aligned (0 padding) on fused mm_rtm2_glu.xclbin!
  - Because block_size=32, every block-diffusion pass executes M = B * 32 rows (32..384 rows
    across speculative branches), saturating XDNA2's 64..512-row AIE2P matrix tiles natively!
  - Exact compact adaLN timestep conditioning, DiagonalWrite prelude injection with noise-init
    recurrent state, LoopholeNorm self-conditioning, halved RoPE (base=500,000), block-causal
    clean-stream KV cache, and official Basil-1B samplers (stepwise, lossless, prefix_eb,
    gated_of, self_of, ancestral).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.weights import DeliWeightStore
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


# Verified Basil-1B paper presets (matching Rhine-AI-Lab/basil samplers.py)
BASIL_DECODE_PRESETS: Dict[str, Tuple[str, dict]] = {
    "stepwise": ("stepwise", {}),
    "lossless": ("eb_ssd", dict(gamma_draft=10.0, k_min=4, k_max=4, gamma_free=0.0, tau_free=0.0, mix_order=True)),
    "prefix_eb": ("eb_ssd", dict(gamma_draft=1.0, k_min=1, k_max=6, gamma_free=0.15, tau_free=0.15, max_free=6, mix_order=False)),
    "prefix_eb_t030": ("eb_ssd", dict(gamma_draft=1.2, k_min=1, k_max=6, gamma_free=0.30, tau_free=0.30, max_free=8, mix_order=False)),
    "gated_of": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.80, max_gap=0.25, tau_draft=1.20, gamma_free=0.15, tau_free=0.15, max_free=6)),
    "gated_of_nofree": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.80, max_gap=0.25, tau_draft=1.20, gamma_free=0.0, tau_free=0.0)),
    "gated_of_strict": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.50, max_gap=0.15, tau_draft=0.90, gamma_free=0.0, tau_free=0.0)),
    "self_of": ("gated_of", dict(k_min=11, k_max=11, tau_of=1e9, max_gap=1e9, tau_draft=0.0, gamma_free=0.0, tau_free=0.0)),
    "ancestral": ("ancestral", dict(steps_per_block=32, temperature=0.0, top_p=1.0, greedy_final=True)),
}

SPECIAL_NAMES = ("im_start", "im_end", "think", "think_end", "eos", "pad")
DEFAULT_SPECIAL_TOKENS: Dict[str, str] = {
    "im_start": "<|im_start|>",
    "im_end": "<|im_end|>",
    "think": "<think>",
    "think_end": "</think>",
    "eos": "<|endoftext|>",
    "pad": "<|pad|>",
}


def _align_tokens(tokens: List[int], pad_id: int, align_block: Optional[int]) -> List[int]:
    if not align_block:
        return list(tokens)
    return [pad_id] * (-len(tokens) % align_block) + list(tokens)


class BasilChatTokenizer:
    """Self-contained ChatML + <think> + block-alignment tokenizer matching Rhine-AI-Lab/basil."""

    def __init__(self, path: Path | str, special: Optional[Dict[str, str]] = None) -> None:
        p = Path(path)
        if p.is_dir():
            cand = p / "tokenizer" / "tokenizer.json"
            p = cand if cand.is_file() else (p / "tokenizer.json")
        if not p.is_file():
            raise FileNotFoundError(f"Basil tokenizer.json not found under {path}")
        raw = p.read_bytes()
        self.tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        spec = json.loads(raw.decode("utf-8"))
        spec["added_tokens"] = []
        self.text_tokenizer = Tokenizer.from_str(json.dumps(spec))

        sp = dict(DEFAULT_SPECIAL_TOKENS)
        if special:
            sp.update(special)
        self.special = sp
        self.ids: Dict[str, int] = {}
        for name in SPECIAL_NAMES:
            txt = sp[name]
            tid = self.tokenizer.token_to_id(txt)
            if tid is None:
                enc = self.tokenizer.encode(txt, add_special_tokens=False).ids
                if len(enc) != 1:
                    raise ValueError(f"Special token {name}={txt!r} not a single token (got {enc})")
                tid = enc[0]
            self.ids[name] = int(tid)

    @property
    def vocab_size(self) -> int:
        return int(self.tokenizer.get_vocab_size())

    @property
    def pad_id(self) -> int:
        return self.ids["pad"]

    @property
    def eos_id(self) -> int:
        return self.ids["eos"]

    @property
    def stop_id(self) -> int:
        return self.ids["im_end"]

    def encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        return list(self.text_tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    @property
    def separator_ids(self) -> List[int]:
        return self.encode_text("\n\n")

    def no_think_prefill(self) -> List[int]:
        sep = self.separator_ids
        return [self.ids["think"]] + sep + [self.ids["think_end"]] + sep

    def prompt_ids(self, prompt: str, align_block: Optional[int] = None) -> List[int]:
        ids = self.ids
        tokens = (
            [ids["im_start"]] + self.encode_text("user\n" + prompt)
            + [ids["im_end"]] + self.encode_text("\n")
            + [ids["im_start"]] + self.encode_text("assistant\n")
        )
        return _align_tokens(tokens, self.pad_id, align_block)

    def format_messages(
        self,
        messages: List[dict],
        *,
        think: bool = True,
        align_block: Optional[int] = 32,
    ) -> List[int]:
        """Format OpenAI-style chat messages into block-aligned Basil ChatML token IDs."""
        ids = self.ids
        tokens: List[int] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    str(item.get("text", "")) if isinstance(item, dict) else str(item)
                    for item in content
                )
            content = str(content or "")
            tokens.extend(
                [ids["im_start"]]
                + self.encode_text(f"{role}\n{content}")
                + [ids["im_end"]]
                + self.encode_text("\n")
            )
        tokens.extend([ids["im_start"]] + self.encode_text("assistant\n"))
        if not think:
            tokens.extend(self.no_think_prefill())
        return _align_tokens(tokens, self.pad_id, align_block)

    def build_prompt(
        self,
        prompt: str,
        reserve: int,
        *,
        think: bool = True,
        max_seq_len: int = 16384,
        align_block: Optional[int] = 32,
    ) -> List[int]:
        tail = 0 if think else len(self.no_think_prefill())
        context = self.prompt_ids(prompt)
        room = (align_block - 1) if align_block else 0
        if len(context) + tail + room + reserve <= max_seq_len:
            return _align_tokens(context + ([] if think else self.no_think_prefill()), self.pad_id, align_block)
        text = self.encode_text(prompt)
        overhead = len(self.prompt_ids("")) + tail
        budget = max_seq_len - reserve - overhead - room
        if budget < 1:
            raise ValueError(f"reserve={reserve} leaves no room in max_seq_len={max_seq_len}")
        text = text[-budget:]
        ids = self.ids
        context = (
            [ids["im_start"]] + self.encode_text("user\n") + text
            + [ids["im_end"]] + self.encode_text("\n")
            + [ids["im_start"]] + self.encode_text("assistant\n")
        )
        return _align_tokens(context + ([] if think else self.no_think_prefill()), self.pad_id, align_block)


@dataclass
class BasilGenStats:
    tokens: int = 0
    forward_passes: int = 0
    verify_iters: int = 0
    total_accepted: int = 0
    total_free_commits: int = 0
    total_draft_k: int = 0
    total_tree_nodes: int = 0
    mix_order_hits: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    elapsed_s: float = 0.0

    @property
    def tps(self) -> float:
        return self.tokens / max(self.elapsed_s, 1e-6)

    @property
    def decode_tps(self) -> float:
        return self.tokens / max(self.decode_s, 1e-6)

    @property
    def tpf(self) -> float:
        return self.tokens / max(self.forward_passes, 1)

    @property
    def acc_per_iter(self) -> float:
        return self.total_accepted / max(self.verify_iters, 1)


class BasilX0KVCache:
    """Pre-allocated clean-stream KV cache indexed by execution schedule step (0..n_steps-1)."""

    def __init__(self, n_steps: int, n_heads: int, head_dim: int, initial_cap: int = 512) -> None:
        self.n_steps = n_steps
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.cap = initial_cap
        self.length = 0
        self.k = torch.empty((n_steps, n_heads, initial_cap, head_dim), dtype=torch.float32)
        self.v = torch.empty((n_steps, n_heads, initial_cap, head_dim), dtype=torch.float32)

    def reset(self) -> None:
        self.length = 0

    def ensure_capacity(self, needed: int) -> None:
        if needed <= self.cap:
            return
        new_cap = max(needed, self.cap * 2)
        new_k = torch.empty((self.n_steps, self.n_heads, new_cap, self.head_dim), dtype=torch.float32)
        new_v = torch.empty((self.n_steps, self.n_heads, new_cap, self.head_dim), dtype=torch.float32)
        if self.length > 0:
            new_k[:, :, : self.length, :] = self.k[:, :, : self.length, :]
            new_v[:, :, : self.length, :] = self.v[:, :, : self.length, :]
        self.k = new_k
        self.v = new_v
        self.cap = new_cap

    def append_step(self, step: int, k_new: torch.Tensor, v_new: torch.Tensor, start: int, end: int) -> None:
        # k_new, v_new: [1, H, S, D]
        self.k[step, :, start:end, :] = k_new[0]
        self.v[step, :, start:end, :] = v_new[0]


def _layer_norm_nobias(x: torch.Tensor, weight_f32: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return F.layer_norm(x, (weight_f32.shape[0],), weight_f32, None, eps)


def _apply_rotary_halved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply halved-convention RoPE to x [B, H, S, D] with cos/sin [B, 1, S, D//2]."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


def _timestep_sinusoidal(t: torch.Tensor, dim: int = 256, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
    )
    args = t.reshape(-1, 1).float() * freqs.unsqueeze(0)
    emb = torch.cat((torch.cos(args), torch.sin(args)), dim=-1)
    if dim % 2:
        emb = torch.cat((emb, torch.zeros_like(emb[:, :1])), dim=-1)
    return emb


class BasilNPURunner:
    """Deli-sliced AMD XDNA2 NPU runner for Basil-1B / Basil-1B-TSD looped block-diffusion DiT."""

    def __init__(
        self,
        model_dir: Path,
        backend: Optional[Xdna2DeliBackend] = None,
        use_npu: bool = True,
        fast_mode: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.use_npu = use_npu and (backend is not None)
        self.fast_mode = fast_mode
        if self.fast_mode:
            configure_low_cpu_host(1)
        self.store = DeliWeightStore(
            self.model_dir,
            backend=backend if self.use_npu else None,
            preload_npu_bos=self.use_npu,
        )
        cfg = self.store.config

        self.vocab_size = int(cfg["vocab_size"])
        self.hidden_size = int(cfg["dim"])
        self.num_layers = int(cfg["n_layers"])
        self.num_heads = int(cfg["n_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.cond_dim = int(cfg.get("cond_dim", 128))
        self.mlp_ratio = int(cfg.get("mlp_ratio", 4))
        self.adaLN = bool(cfg.get("adaLN", True))
        self.rotary_base = float(cfg.get("rotary_base", 500000))
        self.max_seq_len = int(cfg.get("max_seq_len", 16384))
        self.pad_token_id = int(cfg.get("pad_token_id", 1))
        self.block_size = int(cfg.get("block_size", 32))
        self.noise_eps = float(cfg.get("noise_eps", 1e-3))
        self.causal_x0 = bool(cfg.get("causal_x0", False))
        self.causal_xt = bool(cfg.get("causal_xt", False))
        self.align_prompt_to_block = bool(cfg.get("align_prompt_to_block", True))
        self.loophole = bool(cfg.get("loophole", True))
        self.loop_layers: Optional[List[int]] = [int(i) for i in cfg["loop_layers"]] if cfg.get("loop_layers") else None
        self.default_loops = int(cfg.get("loop_inference_loops", 4))
        self.loop_iter_conditioning = bool(cfg.get("loop_iter_conditioning", False))
        self.loop_input_injection: Optional[str] = cfg.get("loop_input_injection", "prelude")
        self.loop_state_init: str = str(cfg.get("loop_state_init", "noise"))
        self.special_tokens: Dict[str, str] = dict(cfg.get("special_tokens") or DEFAULT_SPECIAL_TOKENS)
        self.attn_scaling = self.head_dim ** -0.5

        sc = self.store.scalars

        # Pre-cast compact conditioning & norm weights to FP32 once at startup
        self._sigma_w0 = sc["backbone.sigma_map.mlp.0.weight"].float().contiguous() if self.adaLN else None
        self._sigma_b0 = sc["backbone.sigma_map.mlp.0.bias"].float().contiguous() if self.adaLN else None
        self._sigma_w2 = sc["backbone.sigma_map.mlp.2.weight"].float().contiguous() if self.adaLN else None
        self._sigma_b2 = sc["backbone.sigma_map.mlp.2.bias"].float().contiguous() if self.adaLN else None

        self._loop_map_w0 = sc["backbone.loop_map.mlp.0.weight"].float().contiguous() if "backbone.loop_map.mlp.0.weight" in sc else None
        self._loop_map_b0 = sc["backbone.loop_map.mlp.0.bias"].float().contiguous() if "backbone.loop_map.mlp.0.bias" in sc else None
        self._loop_map_w2 = sc["backbone.loop_map.mlp.2.weight"].float().contiguous() if "backbone.loop_map.mlp.2.weight" in sc else None
        self._loop_map_b2 = sc["backbone.loop_map.mlp.2.bias"].float().contiguous() if "backbone.loop_map.mlp.2.bias" in sc else None

        self._loophole_norm_w = sc["backbone.loophole_norm.weight"].float().contiguous() if self.loophole else None
        self._final_norm_w = sc["backbone.norm.norm_final.weight"].float().contiguous()
        self._final_ada_w = sc["backbone.norm.adaLN_modulation.weight"].float().contiguous() if self.adaLN else None
        self._final_ada_b = sc["backbone.norm.adaLN_modulation.bias"].float().contiguous() if self.adaLN else None

        # Precompute DiagonalWrite alpha & delta vectors once!
        self._has_loop_write = (self.loop_layers is not None) and (self.loop_input_injection is not None)
        if self._has_loop_write:
            gate = sc["backbone.loop_write.gate"].float().contiguous()
            log_rate = sc["backbone.loop_write.log_rate"].float().contiguous()
            self._lw_delta = F.softplus(gate).view(1, 1, self.hidden_size)
            self._lw_alpha = torch.exp(-F.softplus(gate) * torch.exp(log_rate)).view(1, 1, self.hidden_size)
            self._lw_proj_name = "backbone.loop_write.proj.weight"
        else:
            self._lw_delta = None
            self._lw_alpha = None
            self._lw_proj_name = ""

        # Per-layer metadata & FP32 biases/norms/adaLN
        self._layer_norm1_w: List[torch.Tensor] = []
        self._layer_norm2_w: List[torch.Tensor] = []
        self._layer_ada_w: List[Optional[torch.Tensor]] = []
        self._layer_ada_b: List[Optional[torch.Tensor]] = []
        self._layer_mlp0_b: List[torch.Tensor] = []
        self._layer_mlp2_b: List[torch.Tensor] = []
        self._layer_qkv_names: List[str] = []
        self._layer_o_names: List[str] = []
        self._layer_mlp0_names: List[str] = []
        self._layer_mlp2_names: List[str] = []

        for i in range(self.num_layers):
            pfx = f"backbone.layers.{i}"
            self._layer_norm1_w.append(sc[f"{pfx}.norm1.weight"].float().contiguous())
            self._layer_norm2_w.append(sc[f"{pfx}.norm2.weight"].float().contiguous())
            if self.adaLN:
                self._layer_ada_w.append(sc[f"{pfx}.adaLN_modulation.weight"].float().contiguous())
                self._layer_ada_b.append(sc[f"{pfx}.adaLN_modulation.bias"].float().contiguous())
            else:
                self._layer_ada_w.append(None)
                self._layer_ada_b.append(None)
            self._layer_mlp0_b.append(sc[f"{pfx}.mlp.0.bias"].float().contiguous())
            self._layer_mlp2_b.append(sc[f"{pfx}.mlp.2.bias"].float().contiguous())
            self._layer_qkv_names.append(f"{pfx}.attn_qkv.weight")
            self._layer_o_names.append(f"{pfx}.attn_out.weight")
            self._layer_mlp0_names.append(f"{pfx}.mlp.0.weight")
            self._layer_mlp2_names.append(f"{pfx}.mlp.2.weight")

        # RoPE inverse frequencies (exact match to checkpoint buffer)
        if "backbone.rotary_emb.inv_freq" in sc:
            self._inv_freq = sc["backbone.rotary_emb.inv_freq"].float().contiguous()
        else:
            self._inv_freq = 1.0 / (self.rotary_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))

        # Precompute RoPE table up to 4096 positions (grows lazily)
        self._rope_cos, self._rope_sin = self._build_rope_table(4096)

        # Tokenizer (loaded lazily if tokenizer files exist)
        self._tokenizer: Optional[BasilChatTokenizer] = None

    @property
    def tokenizer(self) -> BasilChatTokenizer:
        if self._tokenizer is None:
            self._tokenizer = BasilChatTokenizer(self.model_dir, self.special_tokens)
        return self._tokenizer

    def alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return self.noise_eps + (1.0 - self.noise_eps) * (1.0 - t)

    def _build_rope_table(self, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(length, dtype=torch.float32)
        freqs = torch.outer(pos, self._inv_freq)
        return freqs.cos().contiguous(), freqs.sin().contiguous()

    def _get_rope_range(self, start: int, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need = start + length
        if need > self._rope_cos.shape[0]:
            new_len = max(need, self._rope_cos.shape[0] * 2)
            self._rope_cos, self._rope_sin = self._build_rope_table(new_len)
        # Shape: [1, 1, S, D//2]
        return (
            self._rope_cos[start:need].unsqueeze(0).unsqueeze(0),
            self._rope_sin[start:need].unsqueeze(0).unsqueeze(0),
        )

    def _schedule(self, n_loops: Optional[int] = None) -> Tuple[List[Tuple[int, Optional[int]]], int]:
        if not self.loop_layers:
            return [(i, None) for i in range(self.num_layers)], 1
        loops = self.default_loops if n_loops is None else int(n_loops)
        ls = self.loop_layers[0]
        le = self.loop_layers[-1] + 1
        sched = (
            [(i, None) for i in range(ls)]
            + [(i, it) for it in range(loops) for i in range(ls, le)]
            + [(i, None) for i in range(le, self.num_layers)]
        )
        return sched, loops

    def _conditioning(self, sigma: torch.Tensor) -> Optional[torch.Tensor]:
        """Compute compact sigma embedding [B, cond_dim] (before final SiLU)."""
        if not self.adaLN:
            return None
        assert self._sigma_w0 is not None and self._sigma_w2 is not None
        feats = _timestep_sinusoidal(sigma, dim=256)
        h = F.silu(F.linear(feats, self._sigma_w0, self._sigma_b0))
        return F.linear(h, self._sigma_w2, self._sigma_b2)

    def _loop_conditioning(self, cond: Optional[torch.Tensor], n_loops: int) -> Optional[torch.Tensor]:
        if cond is None or self._loop_map_w0 is None or self._loop_map_w2 is None:
            return None
        idx = torch.arange(n_loops, dtype=torch.float32)
        feats = _timestep_sinusoidal(idx, dim=256)
        h = F.silu(F.linear(feats, self._loop_map_w0, self._loop_map_b0))
        offsets = F.linear(h, self._loop_map_w2, self._loop_map_b2)  # [n_loops, cond_dim]
        return F.silu(cond.unsqueeze(0) + offsets.unsqueeze(1))  # [n_loops, B, cond_dim]

    def _stage_name(self, layer_idx: int, iteration: Optional[int]) -> str:
        if iteration is not None:
            return "core"
        if self.loop_layers and layer_idx < self.loop_layers[0]:
            return "prelude"
        if self.loop_layers and layer_idx > self.loop_layers[-1]:
            return "coda"
        return "layer"

    def _run_block(
        self,
        x: torch.Tensor,
        layer_idx: int,
        step_idx: int,
        iteration: Optional[int],
        cos_b: torch.Tensor,
        sin_b: torch.Tensor,
        c_act: Optional[torch.Tensor],
        *,
        kv_cache: Optional[BasilX0KVCache] = None,
        write_kv_range: Optional[Tuple[int, int]] = None,
        attn_mask: Optional[torch.Tensor] = None,
        hooks: Optional[DeliHookBus] = None,
        use_npu: bool = True,
    ) -> torch.Tensor:
        B, S, D = x.shape
        active_hooks = None if self.fast_mode else hooks
        stage = self._stage_name(layer_idx, iteration)
        loop_id = -1 if iteration is None else iteration

        if active_hooks is not None:
            x = active_hooks.emit(SliceSite(stage, layer_idx, loop_id, "resid_pre"), x.to(torch.bfloat16)).float()

        x_skip = x
        x_norm = _layer_norm_nobias(x, self._layer_norm1_w[layer_idx])

        if self.adaLN and c_act is not None:
            ada_w = self._layer_ada_w[layer_idx]
            ada_b = self._layer_ada_b[layer_idx]
            assert ada_w is not None
            mod = F.linear(c_act, ada_w, ada_b)  # [B, 6 * D]
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(6, dim=-1)
            x_norm = x_norm * (1.0 + scale_msa) + shift_msa
        else:
            gate_msa = gate_mlp = shift_mlp = scale_mlp = None

        # QKV projection on AMD XDNA2 NPU: [B*S, 2048] -> [B*S, 6144]
        qkv = self.store.linear(x_norm, self._layer_qkv_names[layer_idx], act_mode=0, use_npu=use_npu).float()
        qkv = qkv.view(B, S, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, S, head_dim]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = _apply_rotary_halved(q, cos_b, sin_b)
        k = _apply_rotary_halved(k, cos_b, sin_b)

        # Shared-prefix / clean-stream block attention
        if kv_cache is not None and write_kv_range is not None:
            st, en = write_kv_range
            kv_cache.append_step(step_idx, k, v, st, en)
            k_all = kv_cache.k[step_idx, :, :en, :].unsqueeze(0)  # [1, H, en, D]
            v_all = kv_cache.v[step_idx, :, :en, :].unsqueeze(0)
            scores = torch.matmul(q, k_all.transpose(-2, -1)) * self.attn_scaling
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            attn_w = F.softmax(scores, dim=-1)
            attn = torch.matmul(attn_w, v_all)
        elif kv_cache is not None and kv_cache.length > 0:
            kv_len = kv_cache.length
            k_pref = kv_cache.k[step_idx, :, :kv_len, :]  # [H, kv_len, D]
            v_pref = kv_cache.v[step_idx, :, :kv_len, :]
            # Shared-prefix GEMM reads prefix KV cache ONCE across all B speculative branches!
            q_flat = q.transpose(0, 1).reshape(self.num_heads, B * S, self.head_dim)
            s_pref = (
                torch.bmm(q_flat, k_pref.transpose(1, 2))
                .view(self.num_heads, B, S, kv_len)
                .transpose(0, 1)
                * self.attn_scaling
            )
            s_loc = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scaling
            if attn_mask is not None:
                s_loc = s_loc.masked_fill(~attn_mask, float("-inf"))
            s_all = torch.cat((s_pref, s_loc), dim=-1)
            w_all = F.softmax(s_all, dim=-1)
            w_pref = w_all[..., :kv_len]
            w_loc = w_all[..., kv_len:]
            wp_flat = w_pref.transpose(0, 1).reshape(self.num_heads, B * S, kv_len)
            out_pref = torch.bmm(wp_flat, v_pref).view(self.num_heads, B, S, self.head_dim).transpose(0, 1)
            out_loc = torch.matmul(w_loc, v)
            attn = out_pref + out_loc
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scaling
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            attn_w = F.softmax(scores, dim=-1)
            attn = torch.matmul(attn_w, v)

        attn_2d = attn.transpose(1, 2).contiguous().view(B, S, D)
        attn_out = self.store.linear(attn_2d, self._layer_o_names[layer_idx], act_mode=0, use_npu=use_npu).float()
        if active_hooks is not None:
            attn_out = active_hooks.emit(SliceSite(stage, layer_idx, loop_id, "attn_out"), attn_out.to(torch.bfloat16)).float()

        x = x_skip + (gate_msa * attn_out if gate_msa is not None else attn_out)
        if active_hooks is not None:
            x = active_hooks.emit(SliceSite(stage, layer_idx, loop_id, "resid_mid"), x.to(torch.bfloat16)).float()

        h_mlp = _layer_norm_nobias(x, self._layer_norm2_w[layer_idx])
        if shift_mlp is not None and scale_mlp is not None:
            h_mlp = h_mlp * (1.0 + scale_mlp) + shift_mlp

        # GELU-tanh MLP with biases on AMD XDNA2 NPU
        mlp_h = self.store.linear(h_mlp, self._layer_mlp0_names[layer_idx], act_mode=0, use_npu=use_npu).float()
        mlp_h = F.gelu(mlp_h + self._layer_mlp0_b[layer_idx], approximate="tanh")
        mlp_out = self.store.linear(mlp_h, self._layer_mlp2_names[layer_idx], act_mode=0, use_npu=use_npu).float()
        mlp_out = mlp_out + self._layer_mlp2_b[layer_idx]
        if active_hooks is not None:
            mlp_out = active_hooks.emit(SliceSite(stage, layer_idx, loop_id, "mlp_out"), mlp_out.to(torch.bfloat16)).float()

        x = x + (gate_mlp * mlp_out if gate_mlp is not None else mlp_out)
        if active_hooks is not None:
            x = active_hooks.emit(SliceSite(stage, layer_idx, loop_id, "resid_post"), x.to(torch.bfloat16)).float()
        return x

    @torch.no_grad()
    def forward_backbone(
        self,
        input_ids: torch.Tensor,
        pos_start: int,
        sigma: torch.Tensor | float,
        *,
        latent: Optional[torch.Tensor] = None,
        kv_cache: Optional[BasilX0KVCache] = None,
        write_kv_range: Optional[Tuple[int, int]] = None,
        attn_mask: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        use_npu: Optional[bool] = None,
        loop_init_noise: Optional[torch.Tensor] = None,
        noise_generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run full 29-step looped DiT backbone -> (final_norm_out [B, S, D], pre_norm_latent [B, S, D])."""
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        B, S = input_ids.shape
        schedule, loops = self._schedule(n_loops)

        h = self.store.embed(input_ids).float()
        if latent is not None and self.loophole:
            assert self._loophole_norm_w is not None
            lat_f = latent if latent.dtype == torch.float32 else latent.float()
            if lat_f.shape[0] == 1 and B > 1:
                lat_f = lat_f.expand(B, -1, -1)
            h = h + _layer_norm_nobias(lat_f, self._loophole_norm_w)

        sig_t = torch.as_tensor(sigma, dtype=torch.float32)
        if sig_t.ndim == 0:
            sig_t = sig_t.expand(B)
        else:
            sig_t = sig_t.reshape(B)
        cond = self._conditioning(sig_t)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = self._loop_conditioning(cond, loops)
        cos_b, sin_b = self._get_rope_range(pos_start, S)

        write_src: Optional[torch.Tensor] = h if self.loop_input_injection == "embed" else None
        write_term: Optional[torch.Tensor] = None

        for step_idx, (layer_idx, iteration) in enumerate(schedule):
            if iteration is None:
                c_act = base_cond
            else:
                if self._has_loop_write and self.loop_layers and layer_idx == self.loop_layers[0]:
                    if active_hooks is not None:
                        h = active_hooks.emit(SliceSite("loop_entry", -1, iteration, "loop_boundary"), h.to(torch.bfloat16)).float()
                    if write_src is None:
                        write_src = h
                    if write_term is None:
                        # Compute loop_write.proj(write_src) ONCE across all loop iterations (exact!)
                        proj_v = self.store.linear(write_src, self._lw_proj_name, act_mode=0, use_npu=npu).float()
                        write_term = self._lw_delta * proj_v
                    if iteration == 0 and self.loop_state_init == "noise":
                        if loop_init_noise is not None:
                            h = loop_init_noise.float()
                        elif noise_generator is not None:
                            h = torch.randn(h.shape, dtype=torch.float32, generator=noise_generator) * (self.hidden_size ** -0.5)
                        else:
                            h = torch.randn_like(h) * (self.hidden_size ** -0.5)
                    h = self._lw_alpha * h + write_term
                c_act = base_cond if loop_conds is None else loop_conds[iteration]

            h = self._run_block(
                h,
                layer_idx,
                step_idx,
                iteration,
                cos_b,
                sin_b,
                c_act,
                kv_cache=kv_cache,
                write_kv_range=write_kv_range,
                attn_mask=attn_mask,
                hooks=active_hooks,
                use_npu=npu,
            )

            if (
                active_hooks is not None
                and iteration is not None
                and self.loop_layers
                and layer_idx == self.loop_layers[-1]
            ):
                h = active_hooks.emit(SliceSite("loop_exit", -1, iteration, "loop_boundary"), h.to(torch.bfloat16)).float()

        latent_out = h
        out = _layer_norm_nobias(h, self._final_norm_w)
        if self.adaLN and base_cond is not None:
            assert self._final_ada_w is not None
            shift_f, scale_f = F.linear(base_cond, self._final_ada_w, self._final_ada_b).unsqueeze(1).chunk(2, dim=-1)
            out = out * (1.0 + scale_f) + shift_f
        if active_hooks is not None:
            out = active_hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), out.to(torch.bfloat16)).float()
        return out, latent_out

    def create_cache(self, n_loops: Optional[int] = None, initial_cap: int = 512) -> BasilX0KVCache:
        sched, _ = self._schedule(n_loops)
        return BasilX0KVCache(len(sched), self.num_heads, self.head_dim, initial_cap=initial_cap)

    @torch.no_grad()
    def extend_x0_cache(
        self,
        x0: torch.Tensor,
        upto: int,
        cache: BasilX0KVCache,
        *,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        use_npu: Optional[bool] = None,
    ) -> int:
        """Prefill clean x0 tokens [cache.length : upto] into X0KVCache using block-causal attention."""
        start = cache.length
        if upto <= start:
            return 0
        cache.ensure_capacity(upto)
        n_fwd = 0
        # Chunk at <= 512 tokens (exact mm_rtm2_glu tile maximum!)
        pos = start
        while pos < upto:
            chunk_end = min(pos + 512, upto)
            S = chunk_end - pos
            mask: Optional[torch.Tensor] = None
            if S > self.block_size or self.causal_x0:
                rows = torch.arange(pos, chunk_end)
                keys = torch.arange(0, chunk_end)
                if self.causal_x0:
                    mask = (rows[:, None] >= keys[None, :])[None, None]
                else:
                    mask = ((rows[:, None] // self.block_size) >= (keys[None, :] // self.block_size))[None, None]
            self.forward_backbone(
                x0[:, pos:chunk_end],
                pos_start=pos,
                sigma=0.0,
                kv_cache=cache,
                write_kv_range=(pos, chunk_end),
                attn_mask=mask,
                n_loops=n_loops,
                hooks=hooks,
                use_npu=use_npu,
            )
            cache.length = chunk_end
            pos = chunk_end
            n_fwd += 1
        return n_fwd

    @torch.no_grad()
    def forward_block_top1_entropy(
        self,
        xt_batch: torch.Tensor,
        block_index: int,
        alpha_batch: torch.Tensor,
        cache: BasilX0KVCache,
        *,
        latent: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        use_npu: Optional[bool] = None,
        noise_generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Denoise B speculative branches of a 32-token block -> (drawn, max_prob, entropy, latent)."""
        npu = self.use_npu if use_npu is None else use_npu
        lo = block_index * self.block_size
        sigma = -torch.log(alpha_batch.float().clamp(min=1e-12))
        mask: Optional[torch.Tensor] = None
        if self.causal_xt:
            S = xt_batch.shape[1]
            within = torch.arange(S)
            mask = (within[:, None] >= within[None, :])[None, None]
        out, lat_out = self.forward_backbone(
            xt_batch,
            pos_start=lo,
            sigma=sigma,
            latent=latent,
            kv_cache=cache,
            attn_mask=mask,
            n_loops=n_loops,
            hooks=hooks,
            use_npu=npu,
            noise_generator=noise_generator,
        )
        drawn, scores, ent = self.store.lm_head_top1_entropy(out, use_npu=npu)
        return drawn, scores, ent, lat_out

    @torch.no_grad()
    def forward_block_logits(
        self,
        xt_batch: torch.Tensor,
        block_index: int,
        alpha_batch: torch.Tensor,
        cache: BasilX0KVCache,
        *,
        latent: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        use_npu: Optional[bool] = None,
        loop_init_noise: Optional[torch.Tensor] = None,
        noise_generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Denoise block -> (FP32 logits [B, S, V], latent [B, S, D])."""
        npu = self.use_npu if use_npu is None else use_npu
        lo = block_index * self.block_size
        sigma = -torch.log(alpha_batch.float().clamp(min=1e-12))
        out, lat_out = self.forward_backbone(
            xt_batch,
            pos_start=lo,
            sigma=sigma,
            latent=latent,
            kv_cache=cache,
            n_loops=n_loops,
            hooks=hooks,
            use_npu=npu,
            loop_init_noise=loop_init_noise,
            noise_generator=noise_generator,
        )
        logits = self.store.lm_head(out, use_npu=npu)
        return logits, lat_out

    def _fresh_noise(self, shape: Tuple[int, ...], gen: Optional[torch.Generator] = None) -> torch.Tensor:
        return torch.randint(0, self.vocab_size, shape, dtype=torch.long, generator=gen)

    @torch.no_grad()
    def generate_tokens(
        self,
        prompt_ids: List[int],
        *,
        mode: str = "gated_of",
        max_new_tokens: int = 256,
        n_loops: Optional[int] = None,
        max_branches: int = 8,
        seed: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        on_block_done=None,
    ) -> Tuple[List[int], BasilGenStats]:
        """Generate completion token IDs using any official Basil-1B block-diffusion preset."""
        if mode not in BASIL_DECODE_PRESETS:
            raise ValueError(f"Unknown Basil mode={mode!r}; valid: {sorted(BASIL_DECODE_PRESETS)}")
        kind, kw = BASIL_DECODE_PRESETS[mode]
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(int(seed))
        else:
            gen.seed()

        t_all0 = time.perf_counter()
        stats = BasilGenStats()
        B_sz = self.block_size
        p_len = len(prompt_ids)
        budget = min(int(max_new_tokens), self.max_seq_len - p_len)
        if budget <= 0:
            return [], stats

        end_pos = p_len + budget
        max_len = ((end_pos + B_sz - 1) // B_sz) * B_sz
        x0 = torch.full((1, max_len), self.pad_token_id, dtype=torch.long)
        x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long)
        cache = self.create_cache(n_loops=n_loops, initial_cap=max(512, max_len))

        first_block = p_len // B_sz
        last_block = (end_pos - 1) // B_sz
        stop_id = self.tokenizer.stop_id
        eos_id = self.tokenizer.eos_id
        generated: List[int] = []

        # Initial prompt prefill
        t_pf0 = time.perf_counter()
        if first_block * B_sz > 0:
            stats.forward_passes += self.extend_x0_cache(x0, first_block * B_sz, cache, n_loops=n_loops, hooks=hooks)
        stats.prefill_s = time.perf_counter() - t_pf0

        t_dec0 = time.perf_counter()
        if kind == "ancestral":
            steps_per_block = int(kw.get("steps_per_block", 32))
            temperature = float(kw.get("temperature", 0.0))
            top_p = float(kw.get("top_p", 1.0))
            greedy_final = bool(kw.get("greedy_final", True))
            ts = torch.linspace(1.0, 0.0, steps_per_block + 1)
            for b in range(first_block, last_block + 1):
                lo, hi = b * B_sz, (b + 1) * B_sz
                if cache.length < lo:
                    stats.forward_passes += self.extend_x0_cache(x0, lo, cache, n_loops=n_loops, hooks=hooks)
                cols = torch.arange(lo, hi)
                valid = ((cols >= p_len) & (cols < end_pos)).unsqueeze(0)
                if not bool(valid.any()):
                    continue
                xt = torch.where(valid, self._fresh_noise((1, B_sz), gen), x0[:, lo:hi])
                latent = None
                for step in range(steps_per_block):
                    alpha_t = self.alpha_t(ts[step]).reshape(1, 1)
                    alpha_s = self.alpha_t(ts[step + 1]).reshape(1, 1)
                    logits, latent = self.forward_block_logits(
                        xt, b, alpha_t, cache, latent=latent, n_loops=n_loops, hooks=hooks, noise_generator=gen
                    )
                    stats.forward_passes += 1
                    if temperature <= 0.0:
                        probs = F.one_hot(logits.argmax(dim=-1), self.vocab_size).to(torch.float64)
                    else:
                        probs = F.softmax(logits / temperature, dim=-1).to(torch.float64)
                        if top_p < 1.0:
                            ordered, idx = probs.sort(dim=-1, descending=True)
                            keep = (ordered.cumsum(dim=-1) - ordered) < top_p
                            ordered = ordered * keep
                            probs = torch.zeros_like(probs).scatter_(-1, idx, ordered)
                            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    if greedy_final and step == steps_per_block - 1:
                        drawn = probs.argmax(dim=-1)
                    else:
                        p_xt = torch.gather(probs, -1, xt.unsqueeze(-1)).squeeze(-1)
                        at_e = alpha_t.to(torch.float64).expand_as(p_xt)
                        as_e = alpha_s.to(torch.float64).expand_as(p_xt)
                        denom = at_e * self.vocab_size * p_xt + (1.0 - at_e)
                        g_noise = 1e-10 - (torch.rand(probs.shape, dtype=torch.float64, generator=gen) + 1e-10).log()
                        sampled_x0 = (probs / g_noise).argmax(dim=-1)
                        thresh = torch.rand(p_xt.shape, dtype=torch.float64, generator=gen)
                        a_ts = at_e / as_e
                        u_prob = ((1.0 - a_ts) * (1.0 - as_e) / denom).clamp(0.0, 1.0)
                        k_prob = ((at_e * self.vocab_size * p_xt + a_ts - at_e) / denom).clamp(0.0, 1.0)
                        u_draw = self._fresh_noise(xt.shape, gen)
                        keep_or_res = torch.where((u_prob + k_prob).clamp(max=1.0) > thresh, xt, sampled_x0)
                        drawn = torch.where(u_prob > thresh, u_draw, keep_or_res)
                    xt = torch.where(valid, drawn, xt)
                    stats.verify_iters += 1
                x0[:, lo:hi] = torch.where(valid, xt, x0[:, lo:hi])
                s0, s1 = max(p_len, lo) - lo, min(end_pos, hi) - lo
                toks = x0[0, lo + s0 : lo + s1].tolist()
                if on_block_done:
                    on_block_done(toks)
                hit_stop = next((i for i, tid in enumerate(toks) if tid in (stop_id, eos_id)), None)
                if hit_stop is not None:
                    generated.extend(toks[:hit_stop])
                    break
                generated.extend(toks)
            stats.total_accepted = len(generated)
        else:
            ts = torch.linspace(1.0, 0.0, B_sz + 1)
            alphas = self.alpha_t(ts)
            for b in range(first_block, last_block + 1):
                lo, hi = b * B_sz, (b + 1) * B_sz
                if cache.length < lo:
                    stats.forward_passes += self.extend_x0_cache(x0, lo, cache, n_loops=n_loops, hooks=hooks)
                cols = torch.arange(lo, hi)
                valid = (cols >= p_len) & (cols < end_pos)
                n_open = int(valid.sum().item())
                if n_open == 0:
                    continue

                xt = torch.where(valid.unsqueeze(0), self._fresh_noise((1, B_sz), gen), x0[:, lo:hi])
                frozen = torch.zeros(B_sz, dtype=torch.bool)

                if kind == "stepwise":
                    latent_cur = None
                    for step in range(n_open):
                        open_pos = valid & ~frozen
                        drawn, scores, _, latent_cur = self.forward_block_top1_entropy(
                            xt, b, alphas[step : step + 1].reshape(1, 1), cache,
                            latent=latent_cur, n_loops=n_loops, hooks=hooks, noise_generator=gen,
                        )
                        stats.forward_passes += 1
                        pick = int(scores[0].masked_fill(~open_pos, float("-inf")).argmax().item())
                        xt[0, pick] = drawn[0, pick]
                        frozen[pick] = True
                        stats.verify_iters += 1
                        stats.total_accepted += 1
                else:
                    # eb_ssd or gated_of speculative tree verification
                    gamma_draft = float(kw.get("gamma_draft", 1.0))
                    k_min = int(kw.get("k_min", 1))
                    k_max = int(kw.get("k_max", 6))
                    gamma_free = float(kw.get("gamma_free", 0.0))
                    tau_free = float(kw.get("tau_free", 0.0))
                    max_free = int(kw.get("max_free", 6))
                    mix_order = bool(kw.get("mix_order", False))
                    tau_of = float(kw.get("tau_of", 0.80))
                    max_gap = float(kw.get("max_gap", 0.25))
                    tau_draft = float(kw.get("tau_draft", 1.20))

                    step = 0
                    d0, c0, e0, lat0 = self.forward_block_top1_entropy(
                        xt, b, alphas[0:1].reshape(1, 1), cache,
                        latent=None, n_loops=n_loops, hooks=hooks, noise_generator=gen,
                    )
                    stats.forward_passes += 1
                    d_cur, c_cur, ent_cur, lat_cur = d0[0], c0[0], e0[0], lat0[0:1]

                    while n_open > 0:
                        open_pos = valid & ~frozen
                        masked_c = c_cur.masked_fill(~open_pos, float("-inf"))
                        _, sort_idx = torch.sort(masked_c, dim=0, descending=True, stable=True)
                        k_scan = min(n_open, max_free + k_max + 2)
                        top_idx = sort_idx[:k_scan]
                        cand_all = top_idx.tolist()
                        ent_vals = ent_cur[top_idx].tolist()
                        d_vals = d_cur[top_idx].tolist()

                        n_free = 1
                        if tau_free > 0.0 and gamma_free > 0.0 and len(cand_all) > 1 and ent_vals[0] <= tau_free:
                            h_sum = ent_vals[0]
                            h_max = ent_vals[0]
                            for idx_c in range(1, min(len(cand_all), max_free)):
                                hv = ent_vals[idx_c]
                                if hv > tau_free:
                                    break
                                nh_sum = h_sum + hv
                                nh_max = max(h_max, hv)
                                if (nh_sum - nh_max) <= gamma_free:
                                    n_free += 1
                                    h_sum, h_max = nh_sum, nh_max
                                else:
                                    break

                        free_idx = top_idx[:n_free]
                        xt[0, free_idx] = d_cur[free_idx]
                        frozen[free_idx] = True
                        step += n_free
                        n_open -= n_free
                        stats.total_free_commits += max(0, n_free - 1)

                        if n_open <= 0:
                            stats.verify_iters += 1
                            stats.total_accepted += n_free
                            break

                        rem_ents = ent_vals[n_free:]
                        if kind == "eb_ssd":
                            if not rem_ents:
                                m = 0
                            elif gamma_draft <= 0.0 or k_min == k_max:
                                m = min(k_max, len(rem_ents))
                            else:
                                m = min(k_min, len(rem_ents))
                                h_sum = sum(rem_ents[:m])
                                h_max = max(rem_ents[:m]) if m > 0 else 0.0
                                for idx_c in range(m, min(k_max, len(rem_ents))):
                                    hv = rem_ents[idx_c]
                                    nh_sum = h_sum + hv
                                    nh_max = max(h_max, hv)
                                    if (nh_sum - nh_max) <= gamma_draft:
                                        m += 1
                                        h_sum, h_max = nh_sum, nh_max
                                    else:
                                        break
                            m = min(m, (max_branches // 2) if mix_order else (max_branches - 1), n_open)
                        else:
                            if tau_draft > 0.0 and k_min < k_max:
                                m_dyn = 0
                                for hv in rem_ents[:k_max]:
                                    if hv <= tau_draft:
                                        m_dyn += 1
                                    else:
                                        break
                                m = max(k_min, min(k_max, m_dyn + 1))
                            else:
                                m = k_max
                            m = min(m, max_branches - 1, n_open)

                        draft_pos = cand_all[n_free : n_free + m]
                        draft_tok = d_vals[n_free : n_free + m]
                        stats.total_draft_k += m

                        if m == 0:
                            d0, c0, e0, lat0 = self.forward_block_top1_entropy(
                                xt, b, alphas[min(step, B_sz - 1) : min(step, B_sz - 1) + 1].reshape(1, 1), cache,
                                latent=lat_cur, n_loops=n_loops, hooks=hooks, noise_generator=gen,
                            )
                            stats.forward_passes += 1
                            stats.verify_iters += 1
                            stats.total_accepted += n_free
                            d_cur, c_cur, ent_cur, lat_cur = d0[0], c0[0], e0[0], lat0[0:1]
                            continue

                        need_leaf = n_open > m
                        n_primary = (m + 1) if need_leaf else m
                        nodes_xt = [xt[0].clone()]
                        nodes_alpha = [float(alphas[min(step, B_sz - 1)].item())]
                        for j in range(1, n_primary):
                            nxt = nodes_xt[-1].clone()
                            nxt[draft_pos[j - 1]] = draft_tok[j - 1]
                            nodes_xt.append(nxt)
                            nodes_alpha.append(float(alphas[min(step + j, B_sz - 1)].item()))

                        mix_map: Dict[int, int] = {}
                        if kind == "eb_ssd" and mix_order and m >= 2:
                            for j in range(0, m - 1):
                                if step + j + 1 < B_sz and len(nodes_xt) < max_branches:
                                    nxt = nodes_xt[j].clone()
                                    nxt[draft_pos[j + 1]] = draft_tok[j + 1]
                                    mix_map[j] = len(nodes_xt)
                                    nodes_xt.append(nxt)
                                    nodes_alpha.append(float(alphas[step + j + 1].item()))

                        xt_batch = torch.stack(nodes_xt, dim=0)
                        alpha_batch = torch.tensor(nodes_alpha, dtype=torch.float32).unsqueeze(1)
                        stats.total_tree_nodes += len(nodes_xt)

                        drawn_b, scores_b, ent_b, lat_b = self.forward_block_top1_entropy(
                            xt_batch, b, alpha_batch, cache,
                            latent=lat_cur, n_loops=n_loops, hooks=hooks, noise_generator=gen,
                        )
                        stats.forward_passes += 1

                        open_mat = (valid & ~frozen).unsqueeze(0).expand(m, -1).clone()
                        for j in range(1, m):
                            open_mat[j, draft_pos[:j]] = False
                        masked_s = scores_b[:m].masked_fill(~open_mat, float("-inf"))
                        pred_pos_vec = masked_s.argmax(dim=1)
                        pred_score_vec = masked_s.gather(1, pred_pos_vec.unsqueeze(1)).squeeze(1)
                        pred_tok_vec = drawn_b[:m].gather(1, pred_pos_vec.unsqueeze(1)).squeeze(1)

                        pred_pos_list = pred_pos_vec.tolist()
                        pred_score_list = pred_score_vec.tolist()
                        pred_tok_list = pred_tok_vec.tolist()

                        if kind == "gated_of":
                            dpos_t = torch.tensor(draft_pos, dtype=torch.long)
                            v_tok_list = drawn_b[:m].gather(1, dpos_t.unsqueeze(1)).squeeze(1).tolist()
                            v_score_list = scores_b[:m].gather(1, dpos_t.unsqueeze(1)).squeeze(1).tolist()
                            v_ent_list = ent_b[:m].gather(1, dpos_t.unsqueeze(1)).squeeze(1).tolist()
                        else:
                            v_tok_list = v_score_list = v_ent_list = []

                        accepted_extra = 0
                        next_node_idx = 0
                        matched_all = True
                        for j in range(m):
                            dp, dt = draft_pos[j], draft_tok[j]
                            exact_ok = (pred_pos_list[j] == dp) and (pred_tok_list[j] == dt)
                            if kind == "gated_of":
                                gated_ok = (
                                    (v_tok_list[j] == dt)
                                    and (v_ent_list[j] <= tau_of)
                                    and ((pred_score_list[j] - v_score_list[j]) <= max_gap)
                                )
                            else:
                                gated_ok = False
                            if exact_ok or gated_ok:
                                xt[0, dp] = dt
                                frozen[dp] = True
                                step += 1
                                n_open -= 1
                                accepted_extra += 1
                            else:
                                if (
                                    kind == "eb_ssd"
                                    and mix_order
                                    and j in mix_map
                                    and pred_pos_list[j] == draft_pos[j + 1]
                                    and pred_tok_list[j] == draft_tok[j + 1]
                                ):
                                    xt[0, pred_pos_list[j]] = pred_tok_list[j]
                                    frozen[pred_pos_list[j]] = True
                                    step += 1
                                    n_open -= 1
                                    accepted_extra += 1
                                    stats.mix_order_hits += 1
                                    next_node_idx = mix_map[j]
                                    matched_all = False
                                    break
                                next_node_idx = j
                                matched_all = False
                                break

                        stats.verify_iters += 1
                        stats.total_accepted += n_free + accepted_extra

                        if matched_all:
                            if not need_leaf:
                                break
                            next_node_idx = m

                        d_cur = drawn_b[next_node_idx]
                        c_cur = scores_b[next_node_idx]
                        ent_cur = ent_b[next_node_idx]
                        lat_cur = lat_b[next_node_idx : next_node_idx + 1]

                x0[:, lo:hi] = torch.where(valid.unsqueeze(0), xt, x0[:, lo:hi])
                s0, s1 = max(p_len, lo) - lo, min(end_pos, hi) - lo
                toks = x0[0, lo + s0 : lo + s1].tolist()
                if on_block_done:
                    on_block_done(toks)
                hit_stop = next((i for i, tid in enumerate(toks) if tid in (stop_id, eos_id)), None)
                if hit_stop is not None:
                    generated.extend(toks[:hit_stop])
                    break
                generated.extend(toks)

        stats.decode_s = time.perf_counter() - t_dec0
        stats.tokens = len(generated)
        stats.elapsed_s = time.perf_counter() - t_all0
        return generated, stats

    @torch.no_grad()
    def generate(
        self,
        prompt: str | List[int],
        *,
        mode: str = "gated_of",
        max_new_tokens: int = 256,
        think: bool = True,
        n_loops: Optional[int] = None,
        max_branches: int = 8,
        seed: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        skip_special_tokens: bool = False,
        on_block_done=None,
    ) -> Tuple[str, BasilGenStats]:
        """High-level prompt -> text generation helper matching basil-infer API."""
        align_blk = self.block_size if self.align_prompt_to_block else None
        prompt_ids = (
            self.tokenizer.build_prompt(
                prompt,
                max_new_tokens,
                think=think,
                max_seq_len=self.max_seq_len,
                align_block=align_blk,
            )
            if isinstance(prompt, str)
            else list(prompt)
        )
        toks, stats = self.generate_tokens(
            prompt_ids,
            mode=mode,
            max_new_tokens=max_new_tokens,
            n_loops=n_loops,
            max_branches=max_branches,
            seed=seed,
            hooks=hooks,
            on_block_done=on_block_done,
        )
        return self.tokenizer.decode(toks, skip_special_tokens=skip_special_tokens), stats

    def close(self) -> None:
        self.store.close()
