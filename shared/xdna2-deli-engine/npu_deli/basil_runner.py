"""AMD XDNA2 Deli-Sliced DUO Block-Diffusion NPU Runner for Basil-1B & Basil-1B-TSD (DuoDiT).

Runs Rhine-AI/basil-1b and Rhine-AI/basil-1b-tsd (looped uniform-state DUO block-diffusion
DuoDiT, block_size=32) directly on AMD Ryzen AI XDNA2 (aie2p, 32 cores) from system RAM with
0 MiB discrete GPU VRAM:
  - 14 physical DDiT layers -> 29 executed steps per forward pass:
      2 prelude (0..1) + 5 looped core (2..6) x 4 loops (elastic) + 7 coda (7..13)
  - All 58 heavy linear projections (attn_qkv, attn_out, mlp.0, mlp.2, loop_write.proj, output)
    are natively 512-aligned (0 padding) on fused mm_rtm2_glu.xclbin!
  - Because block_size=32, every DUO block-diffusion pass executes M = B * 32 rows (32..512 rows
    across speculative branches or continuous-batching slots), saturating XDNA2's 64..512-row
    AIE2P matrix tiles natively!
  - Exact compact & per-token adaLN timestep conditioning, DiagonalWrite prelude injection with
    noise-init recurrent state, LoopholeNorm self-conditioning, halved RoPE (base=500,000),
    block-causal clean-stream X0KVCache, and the complete official Rhine-AI-Lab/basil DUO
    inference suite:
      * Single-stream fast samplers: stepwise, lossless (Mix-Order SSD), prefix_eb,
        prefix_eb_t030, gated_of, gated_of_nofree, gated_of_strict, self_of
      * Lossless Commutative Recombining Order-DAG + Top-2 Token-Tree: dag_order, dag_tree
      * Official DUO uniform-state posterior sampler: ancestral
      * Rolling Entropy Sampling (RES, arXiv:2611.29066) & Unified EB: res
      * Continuous-batching variable-KV-len DUO engine (`generate_batched`, bs=1..64):
        stepwise, eb_t015, eb_t030, eb_t050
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


# Verified Basil-1B DUO paper presets (matching Rhine-AI-Lab/basil samplers.py, dag_engine.py, res_sampler.py)
BASIL_DAG_PRESETS: Dict[str, dict] = {
    # Fastest provably lossless mode: Commutative Recombining Order-DAG at max_nodes=8 (M=256 exact XDNA2 tile)
    "dag_order": dict(max_nodes=8, spine_len=4, enable_order_dag=True, enable_skip2_dag=True, enable_token_tree=False),
    # Lossless Commutative Recombining Order-DAG + Top-2 Token-Tree at max_nodes=8
    "dag_tree": dict(max_nodes=8, spine_len=4, enable_order_dag=True, enable_skip2_dag=False, enable_token_tree=True),
}

BASIL_DECODE_PRESETS: Dict[str, Tuple[str, dict]] = {
    "stepwise": ("stepwise", {}),
    "lossless": ("eb_ssd", dict(gamma_draft=10.0, k_min=4, k_max=4, gamma_free=0.0, tau_free=0.0, mix_order=True)),
    "dag_order": ("dag", dict(BASIL_DAG_PRESETS["dag_order"])),
    "dag_tree": ("dag", dict(BASIL_DAG_PRESETS["dag_tree"])),
    "prefix_eb": ("eb_ssd", dict(gamma_draft=1.0, k_min=1, k_max=6, gamma_free=0.15, tau_free=0.15, max_free=6, mix_order=False)),
    "prefix_eb_t030": ("eb_ssd", dict(gamma_draft=1.2, k_min=1, k_max=6, gamma_free=0.30, tau_free=0.30, max_free=8, mix_order=False)),
    "gated_of": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.80, max_gap=0.25, tau_draft=1.20, gamma_free=0.15, tau_free=0.15, max_free=6)),
    "gated_of_nofree": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.80, max_gap=0.25, tau_draft=1.20, gamma_free=0.0, tau_free=0.0)),
    "gated_of_strict": ("gated_of", dict(k_min=3, k_max=11, tau_of=0.50, max_gap=0.15, tau_draft=0.90, gamma_free=0.0, tau_free=0.0)),
    "self_of": ("gated_of", dict(k_min=11, k_max=11, tau_of=1e9, max_gap=1e9, tau_draft=0.0, gamma_free=0.0, tau_free=0.0)),
    "ancestral": ("ancestral", dict(steps_per_block=32, temperature=0.0, top_p=1.0, greedy_final=True)),
    "res": ("res", dict(window_size=32, gamma=0.15, min_shift=8, temperature=0.0, temp_decay=0.0, top_p=1.0, renoise=True, freeze=True, sigma_mode="per_tok", simultaneous_encode=True, max_steps_without_commit=32)),
}

BASIL_BATCHED_MODES: Tuple[str, ...] = ("stepwise", "eb_t015", "eb_t030", "eb_t050")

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
    spine_hits: int = 0
    order_dag_hits: int = 0
    order_recombine_hits: int = 0
    token_branch_hits: int = 0
    of_hits: int = 0
    res_commits: int = 0
    res_revisions: int = 0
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


@dataclass
class BasilBatchedStats:
    bs: int
    mode: str
    n_prompts: int
    total_tokens: int
    forward_passes: int
    elapsed_s: float
    sys_tps: float
    steady_sys_tps: float
    per_req_tps: float

    @property
    def tpf(self) -> float:
        return self.total_tokens / max(self.forward_passes, 1)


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
        # k_new, v_new: [1, H, >=end-start, D]
        cnt = end - start
        self.k[step, :, start:end, :] = k_new[0, :, :cnt, :]
        self.v[step, :, start:end, :] = v_new[0, :, :cnt, :]


class BasilBatchedKVCache:
    """Per-slot variable-KV-length BF16 cache for Continuous Batched DUO Block-Diffusion (bs=1..64)."""

    def __init__(self, n_steps: int, bs: int, n_heads: int, max_seq: int, head_dim: int) -> None:
        self.n_steps = n_steps
        self.bs = bs
        self.n_heads = n_heads
        self.max_seq = max_seq
        self.head_dim = head_dim
        self.k = torch.empty((n_steps, bs, n_heads, max_seq, head_dim), dtype=torch.bfloat16)
        self.v = torch.empty((n_steps, bs, n_heads, max_seq, head_dim), dtype=torch.bfloat16)


def eb_accept_mask(entropies: torch.Tensor, gamma: float, frozen: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact Eq. (6) Entropy-Bound acceptance set A_gamma (RES, arXiv:2611.29066)."""
    W = entropies.numel()
    if W == 0:
        return torch.zeros(0, dtype=torch.bool)
    if frozen is not None and bool(frozen.all()):
        return torch.ones(W, dtype=torch.bool)

    eff_h = entropies.float()
    if frozen is not None:
        eff_h = eff_h.masked_fill(frozen, float("inf"))
        n_open = int((~frozen).sum().item())
    else:
        n_open = W

    order = torch.argsort(eff_h, descending=False)
    sorted_h = eff_h[order[:n_open]]
    err = torch.cumsum(sorted_h, dim=0) - sorted_h
    n_acc = max(1, min(int((err <= float(gamma)).sum().item()), n_open))

    acc = torch.zeros(W, dtype=torch.bool)
    acc[order[:n_acc]] = True
    if frozen is not None:
        acc = acc | frozen
    return acc


def _longest_prefix(mask: torch.Tensor) -> int:
    if mask.numel() == 0:
        return 0
    if bool(mask.all()):
        return int(mask.numel())
    return int(torch.nonzero(~mask, as_tuple=False)[0].item())


def _build_res_mask(cache_len: int, l_prev: int, w_den: int) -> torch.Tensor:
    q_len = l_prev + w_den
    kv_len = cache_len + q_len
    mask = torch.zeros((q_len, kv_len), dtype=torch.bool)
    if l_prev > 0:
        mask[:l_prev, :cache_len] = True
        mask[:l_prev, cache_len : cache_len + l_prev] = torch.tril(torch.ones((l_prev, l_prev), dtype=torch.bool))
    if w_den > 0:
        mask[l_prev:, :] = True
    return mask[None, None]


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return probs
    ordered, index = probs.sort(dim=-1, descending=True)
    keep = (ordered.cumsum(dim=-1) - ordered) < top_p
    ordered = ordered * keep
    filtered = torch.zeros_like(probs).scatter_(-1, index, ordered)
    return filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)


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

    def _get_rope_for_positions(self, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-slot RoPE tables for pos_ids [B, S] -> cos, sin [B, 1, S, D//2]."""
        need = int(pos_ids.max().item()) + 1
        if need > self._rope_cos.shape[0]:
            new_len = max(need, self._rope_cos.shape[0] * 2)
            self._rope_cos, self._rope_sin = self._build_rope_table(new_len)
        return (
            self._rope_cos[pos_ids].unsqueeze(1),
            self._rope_sin[pos_ids].unsqueeze(1),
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
        """Compute sigma embedding [*sigma.shape, cond_dim] (before final SiLU). Accepts [B] or [B, S]."""
        if not self.adaLN:
            return None
        assert self._sigma_w0 is not None and self._sigma_w2 is not None
        orig_shape = sigma.shape
        feats = _timestep_sinusoidal(sigma, dim=256)
        h = F.silu(F.linear(feats, self._sigma_w0, self._sigma_b0))
        return F.linear(h, self._sigma_w2, self._sigma_b2).reshape(*orig_shape, self.cond_dim)

    def _loop_conditioning(self, cond: Optional[torch.Tensor], n_loops: int) -> Optional[torch.Tensor]:
        if cond is None or self._loop_map_w0 is None or self._loop_map_w2 is None:
            return None
        idx = torch.arange(n_loops, dtype=torch.float32)
        feats = _timestep_sinusoidal(idx, dim=256)
        h = F.silu(F.linear(feats, self._loop_map_w0, self._loop_map_b0))
        offsets = F.linear(h, self._loop_map_w2, self._loop_map_b2)  # [n_loops, cond_dim]
        bcast = (n_loops,) + (1,) * (cond.ndim - 1) + (offsets.shape[-1],)
        return F.silu(cond.unsqueeze(0) + offsets.view(bcast))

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
        batched_kv: Optional[Tuple[BasilBatchedKVCache, List[int], List[int]]] = None,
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
            mod = F.linear(c_act, ada_w, ada_b)  # [B, 6 * D] or [B, S, 6 * D]
            if mod.ndim == 2:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(6, dim=-1)
            else:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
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

        # Attention: continuous batched variable-KV-len, clean-stream/RES cache write, shared-prefix, or local
        if batched_kv is not None:
            b_cache, kv_lens, write_mask = batched_kv
            attn = torch.empty_like(q)
            k_slot_cache = b_cache.k[step_idx]
            v_slot_cache = b_cache.v[step_idx]
            for bi in range(B):
                kl = kv_lens[bi]
                if write_mask[bi]:
                    k_slot_cache[bi, :, kl : kl + S, :] = k[bi].to(torch.bfloat16)
                    v_slot_cache[bi, :, kl : kl + S, :] = v[bi].to(torch.bfloat16)
                if kl > 0:
                    kp = k_slot_cache[bi, :, :kl, :].float()
                    vp = v_slot_cache[bi, :, :kl, :].float()
                    s_pref = torch.bmm(q[bi], kp.transpose(1, 2)) * self.attn_scaling
                    s_loc = torch.bmm(q[bi], k[bi].transpose(1, 2)) * self.attn_scaling
                    w_all = F.softmax(torch.cat((s_pref, s_loc), dim=-1), dim=-1)
                    attn[bi] = torch.bmm(w_all[..., :kl], vp) + torch.bmm(w_all[..., kl:], v[bi])
                else:
                    s_loc = torch.bmm(q[bi], k[bi].transpose(1, 2)) * self.attn_scaling
                    w_loc = F.softmax(s_loc, dim=-1)
                    attn[bi] = torch.bmm(w_loc, v[bi])
        elif kv_cache is not None and write_kv_range is not None:
            st, en = write_kv_range
            kv_cache.append_step(step_idx, k, v, st, en)
            if S == (en - st):
                k_all = kv_cache.k[step_idx, :, :en, :].unsqueeze(0)  # [1, H, en, D]
                v_all = kv_cache.v[step_idx, :, :en, :].unsqueeze(0)
            else:
                # Simultaneous RES encode: first (en - st) tokens written to cache, full S attended
                if st > 0:
                    k_all = torch.cat((kv_cache.k[step_idx, :, :st, :].unsqueeze(0), k), dim=2)
                    v_all = torch.cat((kv_cache.v[step_idx, :, :st, :].unsqueeze(0), v), dim=2)
                else:
                    k_all, v_all = k, v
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
                if attn_mask.shape[-1] == kv_len + S:
                    s_all = torch.cat((s_pref, s_loc), dim=-1).masked_fill(~attn_mask, float("-inf"))
                else:
                    s_loc = s_loc.masked_fill(~attn_mask, float("-inf"))
                    s_all = torch.cat((s_pref, s_loc), dim=-1)
            else:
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
        pos_ids: Optional[torch.Tensor] = None,
        latent: Optional[torch.Tensor] = None,
        latent_mask: Optional[torch.Tensor] = None,
        latent_offset: int = 0,
        kv_cache: Optional[BasilX0KVCache] = None,
        write_kv_range: Optional[Tuple[int, int]] = None,
        batched_kv: Optional[Tuple[BasilBatchedKVCache, List[int], List[int]]] = None,
        attn_mask: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        use_npu: Optional[bool] = None,
        loop_init_noise: Optional[torch.Tensor] = None,
        noise_generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run full 29-step looped DuoDiT backbone -> (final_norm_out [B, S, D], pre_norm_latent [B, S, D])."""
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
            lat_norm = _layer_norm_nobias(lat_f, self._loophole_norm_w)
            if latent_mask is not None:
                lat_norm = lat_norm * latent_mask.float()
            if latent_offset > 0 or lat_norm.shape[1] < S:
                h = h.clone()
                h[:, latent_offset : latent_offset + lat_norm.shape[1], :] += lat_norm
            else:
                h = h + lat_norm

        sig_t = torch.as_tensor(sigma, dtype=torch.float32)
        if sig_t.ndim == 0:
            sig_t = sig_t.expand(B)
        elif sig_t.ndim == 2 and sig_t.shape == (B, S):
            pass  # per-token sigma [B, S] (e.g. Rolling Entropy Sampling)
        else:
            sig_t = sig_t.reshape(B)
        cond = self._conditioning(sig_t)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = self._loop_conditioning(cond, loops)
        if pos_ids is not None:
            cos_b, sin_b = self._get_rope_for_positions(pos_ids)
        else:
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
                batched_kv=batched_kv,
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
            f_mod = F.linear(base_cond, self._final_ada_w, self._final_ada_b)
            if f_mod.ndim == 2:
                shift_f, scale_f = f_mod.unsqueeze(1).chunk(2, dim=-1)
            else:
                shift_f, scale_f = f_mod.chunk(2, dim=-1)
            out = out * (1.0 + scale_f) + shift_f
        if active_hooks is not None:
            out = active_hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), out.to(torch.bfloat16)).float()
        return out, latent_out

    def create_cache(self, n_loops: Optional[int] = None, initial_cap: int = 512) -> BasilX0KVCache:
        sched, _ = self._schedule(n_loops)
        return BasilX0KVCache(len(sched), self.num_heads, self.head_dim, initial_cap=initial_cap)

    def create_batched_cache(self, bs: int, max_seq: int, n_loops: Optional[int] = None) -> BasilBatchedKVCache:
        sched, _ = self._schedule(n_loops)
        return BasilBatchedKVCache(len(sched), bs, self.num_heads, max_seq, self.head_dim)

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
    def forward_block_top2_entropy(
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Denoise B DAG/tree branches of a 32-token block -> (id1, p1, id2, p2, entropy, latent)."""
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
        id1, p1, id2, p2, ent = self.store.lm_head_top2_entropy(out, use_npu=npu)
        return id1, p1, id2, p2, ent, lat_out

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

    def _res_window_sigmas(
        self,
        w_den: int,
        *,
        sigma_mode: str,
        step_in_block: int,
        max_steps: int,
        n_accepted_prev: int,
        ever_accepted_mask: Optional[torch.Tensor] = None,
        t_min: float = 0.03,
        t_max: float = 0.95,
    ) -> torch.Tensor:
        if sigma_mode == "per_tok":
            t_noisy = max(0.05, 1.0 - step_in_block / max(1, max_steps))
            if ever_accepted_mask is not None and ever_accepted_mask.numel() == w_den:
                ts = torch.where(
                    ever_accepted_mask,
                    torch.full((w_den,), t_min, dtype=torch.float32),
                    torch.full((w_den,), t_noisy, dtype=torch.float32),
                )
            else:
                ts = torch.full((w_den,), t_noisy, dtype=torch.float32)
        elif sigma_mode == "position":
            ts = torch.tensor([t_min], dtype=torch.float32) if w_den == 1 else torch.linspace(t_min, t_max, w_den)
        elif sigma_mode == "adaptive":
            ts = torch.full((w_den,), max(0.02, min(1.0, (w_den - n_accepted_prev) / max(1, w_den))), dtype=torch.float32)
        elif sigma_mode == "schedule":
            ts = torch.full((w_den,), max(0.01, 1.0 - step_in_block / max(1, max_steps)), dtype=torch.float32)
        else:
            raise ValueError(f"Unknown RES sigma_mode={sigma_mode!r}")
        alpha_t = self.alpha_t(ts)
        return (-torch.log(alpha_t.clamp(min=1e-12))).unsqueeze(0)  # [1, w_den]

    @torch.no_grad()
    def _generate_res_tokens(
        self,
        prompt_ids: List[int],
        *,
        max_new_tokens: int,
        n_loops: Optional[int],
        gen: torch.Generator,
        hooks: Optional[DeliHookBus],
        on_block_done,
        window_size: int = 32,
        gamma: float = 0.15,
        min_shift: int = 8,
        temperature: float = 0.0,
        temp_decay: float = 0.0,
        top_p: float = 1.0,
        renoise: bool = True,
        freeze: bool = True,
        sigma_mode: str = "per_tok",
        simultaneous_encode: bool = True,
        max_steps_without_commit: int = 32,
    ) -> Tuple[List[int], BasilGenStats]:
        """Rolling Entropy Sampling (RES, arXiv:2611.29066) & Unified EB on AMD XDNA2 NPU."""
        t_all0 = time.perf_counter()
        stats = BasilGenStats()
        npu = self.use_npu
        V = self.vocab_size
        stop_id = self.tokenizer.stop_id
        eos_id = self.tokenizer.eos_id

        p_len = len(prompt_ids)
        budget = min(int(max_new_tokens), self.max_seq_len - p_len)
        if budget <= 0:
            return [], stats

        cache = self.create_cache(n_loops=n_loops, initial_cap=max(512, p_len + budget + window_size))
        t_pf0 = time.perf_counter()
        if p_len > 0:
            x0_prompt = torch.tensor([prompt_ids], dtype=torch.long)
            stats.forward_passes += self.extend_x0_cache(x0_prompt, p_len, cache, n_loops=n_loops, hooks=hooks)
        stats.prefill_s = time.perf_counter() - t_pf0

        t_dec0 = time.perf_counter()
        W = min(int(window_size), budget)
        l_min = max(1, min(int(min_shift), W))
        window = self._fresh_noise((W,), gen)
        latent_win: Optional[torch.Tensor] = None
        ever_accepted = torch.zeros(W, dtype=torch.bool)
        prev_accepted_toks = torch.full((W,), -1, dtype=torch.long)
        frozen_mask = torch.zeros(W, dtype=torch.bool) if freeze else None

        pending_commit: Optional[torch.Tensor] = None
        generated: List[int] = []
        steps_since_commit = 0
        n_acc_prev = 0

        while len(generated) < budget:
            remaining = budget - len(generated)
            l_prev = int(pending_commit.numel()) if pending_commit is not None else 0
            w_den = min(W, remaining)

            if window.numel() < w_den:
                extra = w_den - window.numel()
                window = torch.cat((window, self._fresh_noise((extra,), gen)))
                ever_accepted = torch.cat((ever_accepted, torch.zeros(extra, dtype=torch.bool)))
                prev_accepted_toks = torch.cat((prev_accepted_toks, torch.full((extra,), -1, dtype=torch.long)))
                if frozen_mask is not None:
                    frozen_mask = torch.cat((frozen_mask, torch.zeros(extra, dtype=torch.bool)))
                if latent_win is not None:
                    latent_win = torch.cat((latent_win, torch.zeros((1, extra, latent_win.shape[-1]), dtype=latent_win.dtype)), dim=1)
            win_active = window[:w_den]

            if not simultaneous_encode and l_prev > 0:
                assert pending_commit is not None
                cache.ensure_capacity(cache.length + l_prev)
                enc_mask = _build_res_mask(cache.length, l_prev, 0)
                self.forward_backbone(
                    pending_commit.unsqueeze(0),
                    pos_start=cache.length,
                    sigma=torch.zeros((1, l_prev), dtype=torch.float32),
                    kv_cache=cache,
                    write_kv_range=(cache.length, cache.length + l_prev),
                    attn_mask=enc_mask,
                    n_loops=n_loops,
                    hooks=hooks,
                    use_npu=npu,
                    noise_generator=gen,
                )
                cache.length += l_prev
                stats.forward_passes += 1
                pending_commit = None
                l_prev = 0

            seq_toks = (
                torch.cat((pending_commit, win_active), dim=0).unsqueeze(0)
                if (pending_commit is not None and l_prev > 0)
                else win_active.unsqueeze(0)
            )
            mask = _build_res_mask(cache.length, l_prev, w_den)
            den_sigma = self._res_window_sigmas(
                w_den,
                sigma_mode=sigma_mode,
                step_in_block=steps_since_commit,
                max_steps=max_steps_without_commit,
                n_accepted_prev=n_acc_prev,
                ever_accepted_mask=ever_accepted[:w_den],
            )
            sigma_all = (
                torch.cat((torch.zeros((1, l_prev), dtype=torch.float32), den_sigma), dim=1)
                if l_prev > 0
                else den_sigma
            )

            write_rng = None
            if l_prev > 0:
                cache.ensure_capacity(cache.length + l_prev)
                write_rng = (cache.length, cache.length + l_prev)

            lat_slice = latent_win[:, :w_den, :] if (self.loophole and latent_win is not None) else None
            out_h, new_lat = self.forward_backbone(
                seq_toks,
                pos_start=cache.length,
                sigma=sigma_all,
                latent=lat_slice,
                latent_offset=l_prev,
                kv_cache=cache,
                write_kv_range=write_rng,
                attn_mask=mask,
                n_loops=n_loops,
                hooks=hooks,
                use_npu=npu,
                noise_generator=gen,
            )
            stats.forward_passes += 1
            stats.verify_iters += 1

            if l_prev > 0:
                cache.length += l_prev
                pending_commit = None

            out_den = out_h[:, l_prev:, :]
            if self.loophole:
                den_lat = new_lat[:, l_prev:, :]
                latent_win = (
                    den_lat
                    if (latent_win is None or latent_win.shape[1] == w_den)
                    else torch.cat((den_lat, latent_win[:, w_den:, :]), dim=1)
                )

            if temperature <= 0.0:
                drawn_d, _, ent_d = self.store.lm_head_top1_entropy(out_den, use_npu=npu)
                x_hat = drawn_d[0]
                ent = ent_d[0]
            else:
                logits = self.store.lm_head(out_den, use_npu=npu)[0]
                probs_t1 = F.softmax(logits.float(), dim=-1)
                ent = -(probs_t1 * probs_t1.clamp_min(1e-12).log()).sum(dim=-1)
                if temp_decay > 0.0 and w_den > 1:
                    pos_frac = torch.linspace(0.0, 1.0, w_den)
                    t_pos = (temperature * (1.0 - temp_decay * (1.0 - pos_frac))).clamp_min(1e-3).unsqueeze(-1)
                    draw_p = F.softmax(logits.float() / t_pos, dim=-1)
                else:
                    draw_p = F.softmax(logits.float() / temperature, dim=-1)
                draw_p = _top_p_filter(draw_p, top_p)
                x_hat = torch.multinomial(draw_p, 1, generator=gen).squeeze(-1)

            f_slice = frozen_mask[:w_den] if frozen_mask is not None else None
            acc = eb_accept_mask(ent, gamma, frozen=f_slice)
            n_acc_prev = int(acc.sum().item())

            already = ever_accepted[:w_den] & acc
            if bool(already.any()):
                stats.res_revisions += int((already & (prev_accepted_toks[:w_den] != x_hat)).sum().item())

            if freeze and frozen_mask is not None:
                newly_acc = acc & ~frozen_mask[:w_den]
                new_win = torch.where(newly_acc, x_hat, win_active)
                if renoise:
                    unacc = ~acc & ~frozen_mask[:w_den]
                    new_win = torch.where(unacc, self._fresh_noise((w_den,), gen), new_win)
                frozen_mask[:w_den] = frozen_mask[:w_den] | acc
            else:
                new_win = torch.where(acc, x_hat, self._fresh_noise((w_den,), gen) if renoise else win_active)

            window[:w_den] = new_win
            ever_accepted[:w_den] = ever_accepted[:w_den] | acc
            prev_accepted_toks[:w_den] = torch.where(acc, x_hat, prev_accepted_toks[:w_den])

            pref = _longest_prefix(acc)
            steps_since_commit += 1
            eff_l_min = min(l_min, w_den)
            commit_len = 0
            if pref >= eff_l_min:
                commit_len = pref
            elif steps_since_commit >= max_steps_without_commit:
                commit_len = w_den if l_min >= W else max(1, pref, eff_l_min)
                window[:commit_len] = torch.where(acc[:commit_len], window[:commit_len], x_hat[:commit_len])

            if commit_len > 0:
                committed = window[:commit_len].clone()
                toks_list = committed.tolist()
                if on_block_done:
                    on_block_done(toks_list)
                hit_stop = next((i for i, tid in enumerate(toks_list) if tid in (stop_id, eos_id)), None)
                generated.extend(toks_list[:hit_stop] if hit_stop is not None else toks_list)
                stats.res_commits += 1
                stats.total_accepted += commit_len
                steps_since_commit = 0
                if hit_stop is not None or len(generated) >= budget:
                    break

                pending_commit = committed
                next_W = min(W, budget - len(generated))
                tail_keep = window[commit_len:]
                if tail_keep.numel() < next_W:
                    need = next_W - tail_keep.numel()
                    window = torch.cat((tail_keep, self._fresh_noise((need,), gen)))
                    ever_accepted = torch.cat((ever_accepted[commit_len:], torch.zeros(need, dtype=torch.bool)))
                    prev_accepted_toks = torch.cat((prev_accepted_toks[commit_len:], torch.full((need,), -1, dtype=torch.long)))
                    if frozen_mask is not None:
                        frozen_mask = torch.cat((frozen_mask[commit_len:], torch.zeros(need, dtype=torch.bool)))
                    if latent_win is not None:
                        lat_keep = latent_win[:, commit_len:, :]
                        latent_win = torch.cat((lat_keep, torch.zeros((1, need, lat_keep.shape[-1]), dtype=lat_keep.dtype)), dim=1)
                else:
                    window = tail_keep[:next_W].clone()
                    ever_accepted = ever_accepted[commit_len : commit_len + next_W].clone()
                    prev_accepted_toks = prev_accepted_toks[commit_len : commit_len + next_W].clone()
                    if frozen_mask is not None:
                        frozen_mask = frozen_mask[commit_len : commit_len + next_W].clone()
                    if latent_win is not None:
                        latent_win = latent_win[:, commit_len : commit_len + next_W, :].clone()
                n_acc_prev = int(ever_accepted.sum().item())

        stats.decode_s = time.perf_counter() - t_dec0
        stats.tokens = len(generated)
        stats.elapsed_s = time.perf_counter() - t_all0
        return generated, stats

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
        steps_per_block: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        gamma: Optional[float] = None,
        min_shift: Optional[int] = None,
    ) -> Tuple[List[int], BasilGenStats]:
        """Generate completion token IDs using any official Basil-1B DUO block-diffusion preset."""
        if mode not in BASIL_DECODE_PRESETS:
            raise ValueError(f"Unknown Basil mode={mode!r}; valid: {sorted(BASIL_DECODE_PRESETS)}")
        kind, base_kw = BASIL_DECODE_PRESETS[mode]
        kw = dict(base_kw)
        if steps_per_block is not None:
            kw["steps_per_block"] = int(steps_per_block)
        if temperature is not None:
            kw["temperature"] = float(temperature)
        if top_p is not None:
            kw["top_p"] = float(top_p)
        if gamma is not None:
            kw["gamma"] = float(gamma)
        if min_shift is not None:
            kw["min_shift"] = int(min_shift)

        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(int(seed))
        else:
            gen.seed()

        if kind == "res":
            return self._generate_res_tokens(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                n_loops=n_loops,
                gen=gen,
                hooks=hooks,
                on_block_done=on_block_done,
                **kw,
            )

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
            spb = int(kw.get("steps_per_block", 32))
            temp = float(kw.get("temperature", 0.0))
            tp = float(kw.get("top_p", 1.0))
            greedy_final = bool(kw.get("greedy_final", True))
            ts = torch.linspace(1.0, 0.0, spb + 1)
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
                for step in range(spb):
                    alpha_t = self.alpha_t(ts[step]).reshape(1, 1)
                    alpha_s = self.alpha_t(ts[step + 1]).reshape(1, 1)
                    logits, latent = self.forward_block_logits(
                        xt, b, alpha_t, cache, latent=latent, n_loops=n_loops, hooks=hooks, noise_generator=gen
                    )
                    stats.forward_passes += 1
                    if temp <= 0.0:
                        probs = F.one_hot(logits.argmax(dim=-1), self.vocab_size).to(torch.float64)
                    else:
                        probs = F.softmax(logits / temp, dim=-1).to(torch.float64)
                        if tp < 1.0:
                            probs = _top_p_filter(probs, tp)
                    if greedy_final and step == spb - 1:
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
        elif kind == "dag":
            # Commutative Recombining Speculative Order-DAG + optional Top-2 Token-Tree (dag_engine.py)
            max_nodes = min(int(kw.get("max_nodes", 8)), max_branches)
            spine_len = int(kw.get("spine_len", 4))
            enable_order_dag = bool(kw.get("enable_order_dag", True))
            enable_skip2_dag = bool(kw.get("enable_skip2_dag", True))
            enable_token_tree = bool(kw.get("enable_token_tree", False))
            tok_branch_min_p2 = float(kw.get("tok_branch_min_p2", 0.04))
            tok_branch_cont = int(kw.get("tok_branch_cont", 2))
            tau_of = float(kw.get("tau_of", 0.0))
            max_gap = float(kw.get("max_gap", 0.25))
            gamma_free = float(kw.get("gamma_free", 0.0))
            tau_free = float(kw.get("tau_free", 0.0))
            max_free = int(kw.get("max_free", 6))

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
                step = 0

                if enable_token_tree:
                    id1_0, p1_0, id2_0, p2_0, e0, lat0 = self.forward_block_top2_entropy(
                        xt, b, alphas[0:1].reshape(1, 1), cache,
                        latent=None, n_loops=n_loops, hooks=hooks, noise_generator=gen,
                    )
                    d1_cur, p1_cur, d2_cur, p2_cur, ent_cur, lat_cur = (
                        id1_0[0], p1_0[0], id2_0[0], p2_0[0], e0[0], lat0[0:1]
                    )
                else:
                    id1_0, p1_0, e0, lat0 = self.forward_block_top1_entropy(
                        xt, b, alphas[0:1].reshape(1, 1), cache,
                        latent=None, n_loops=n_loops, hooks=hooks, noise_generator=gen,
                    )
                    d1_cur, p1_cur, ent_cur, lat_cur = id1_0[0], p1_0[0], e0[0], lat0[0:1]
                    d2_cur = d1_cur
                    p2_cur = torch.zeros_like(p1_cur)
                stats.forward_passes += 1

                while n_open > 0:
                    open_pos = valid & ~frozen
                    masked_p1 = p1_cur.masked_fill(~open_pos, float("-inf"))
                    _, sort_idx = torch.sort(masked_p1, dim=0, descending=True, stable=True)
                    k_scan = min(n_open, max_free + spine_len + 4)
                    top_idx = sort_idx[:k_scan]
                    cand_all = top_idx.tolist()
                    d1_vals = d1_cur[top_idx].tolist()
                    d2_vals = d2_cur[top_idx].tolist()
                    p2_vals = p2_cur[top_idx].tolist()
                    ent_vals = ent_cur[top_idx].tolist()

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
                    xt[0, free_idx] = d1_cur[free_idx]
                    frozen[free_idx] = True
                    step += n_free
                    n_open -= n_free
                    stats.total_free_commits += max(0, n_free - 1)

                    if n_open <= 0:
                        stats.verify_iters += 1
                        stats.total_accepted += n_free
                        break

                    rem_pos = cand_all[n_free:]
                    rem_d1 = d1_vals[n_free:]
                    rem_d2 = d2_vals[n_free:]
                    rem_p2 = p2_vals[n_free:]
                    m = min(spine_len, len(rem_pos), max_nodes - 1)
                    need_leaf = n_open > m
                    spine_nodes_cnt = (m + 1) if need_leaf else m

                    state_to_id: Dict[frozenset, int] = {}
                    node_states: List[frozenset] = []
                    node_depths: List[int] = []
                    children: List[Dict[Tuple[int, int], Tuple[int, str]]] = []
                    nodes_xt: List[torch.Tensor] = [xt[0].clone()]
                    nodes_alpha: List[float] = [float(alphas[min(step, B_sz - 1)].item())]

                    root_s: frozenset = frozenset()
                    state_to_id[root_s] = 0
                    node_states.append(root_s)
                    node_depths.append(0)
                    children.append({})

                    def add_node(parent_id: int, pos_e: int, tok_e: int, edge_kind: str) -> int:
                        new_state = node_states[parent_id] | {(pos_e, tok_e)}
                        existing = state_to_id.get(new_state)
                        if existing is not None:
                            children[parent_id][(pos_e, tok_e)] = (existing, "recombine")
                            return existing
                        if len(nodes_xt) >= max_nodes:
                            return -1
                        nid = len(nodes_xt)
                        state_to_id[new_state] = nid
                        node_states.append(new_state)
                        dep = node_depths[parent_id] + 1
                        node_depths.append(dep)
                        children.append({})
                        nxt_xt = nodes_xt[parent_id].clone()
                        nxt_xt[pos_e] = tok_e
                        nodes_xt.append(nxt_xt)
                        nodes_alpha.append(float(alphas[min(step + dep, B_sz - 1)].item()))
                        children[parent_id][(pos_e, tok_e)] = (nid, edge_kind)
                        return nid

                    spine_ids = [0]
                    for j in range(spine_nodes_cnt - 1):
                        nid = add_node(spine_ids[-1], rem_pos[j], rem_d1[j], "spine")
                        if nid < 0:
                            break
                        spine_ids.append(nid)

                    if enable_order_dag and m >= 2:
                        max_swap_j = min(len(spine_ids) - 1, m - 1)
                        for j in range(max_swap_j):
                            if len(nodes_xt) >= max_nodes or step + j + 1 >= B_sz:
                                break
                            swap_id = add_node(spine_ids[j], rem_pos[j + 1], rem_d1[j + 1], "order_dag")
                            if swap_id >= 0:
                                recomb_state = node_states[swap_id] | {(rem_pos[j], rem_d1[j])}
                                if recomb_state in state_to_id:
                                    children[swap_id][(rem_pos[j], rem_d1[j])] = (state_to_id[recomb_state], "recombine")

                        if enable_skip2_dag and m >= 3:
                            for j in (0, 1):
                                if j + 2 >= m or len(nodes_xt) + 1 >= max_nodes or step + j + 2 >= B_sz:
                                    break
                                s2_id = add_node(spine_ids[j], rem_pos[j + 2], rem_d1[j + 2], "order_dag")
                                if s2_id >= 0 and len(nodes_xt) < max_nodes:
                                    s2a = add_node(s2_id, rem_pos[j], rem_d1[j], "order_dag")
                                    if s2a >= 0:
                                        rc3 = node_states[s2a] | {(rem_pos[j + 1], rem_d1[j + 1])}
                                        if rc3 in state_to_id:
                                            children[s2a][(rem_pos[j + 1], rem_d1[j + 1])] = (state_to_id[rc3], "recombine")

                    if enable_token_tree and len(nodes_xt) < max_nodes:
                        ranked_tok = sorted(
                            range(min(m, len(spine_ids))),
                            key=lambda j: rem_p2[j] * (0.82 ** j),
                            reverse=True,
                        )
                        for j in ranked_tok:
                            if len(nodes_xt) >= max_nodes:
                                break
                            if rem_p2[j] < tok_branch_min_p2 or rem_d2[j] == rem_d1[j] or step + j + 1 >= B_sz:
                                continue
                            cur_b = add_node(spine_ids[j], rem_pos[j], rem_d2[j], "token_branch")
                            if cur_b < 0:
                                continue
                            n_cont = tok_branch_cont if rem_p2[j] >= 0.12 else min(1, tok_branch_cont)
                            for c_step in range(1, n_cont + 1):
                                if j + c_step >= m or len(nodes_xt) >= max_nodes or step + j + c_step + 1 >= B_sz:
                                    break
                                cur_b = add_node(cur_b, rem_pos[j + c_step], rem_d1[j + c_step], "token_branch")
                                if cur_b < 0:
                                    break

                        # Fill remaining even AIE2P tile slot (m=64 = 2 branches) with free top-2 branches
                        tile_pad = min(max_nodes, ((len(nodes_xt) + 1) // 2) * 2)
                        if len(nodes_xt) < tile_pad:
                            for j in range(min(m, len(spine_ids))):
                                if len(nodes_xt) >= tile_pad:
                                    break
                                if rem_d2[j] != rem_d1[j] and (rem_pos[j], rem_d2[j]) not in children[spine_ids[j]]:
                                    if step + j + 1 < B_sz:
                                        add_node(spine_ids[j], rem_pos[j], rem_d2[j], "token_branch")

                    xt_batch = torch.stack(nodes_xt, dim=0)
                    alpha_batch = torch.tensor(nodes_alpha, dtype=torch.float32).unsqueeze(1)
                    stats.total_tree_nodes += len(nodes_xt)
                    stats.total_draft_k += m

                    if enable_token_tree:
                        id1_b, p1_b, id2_b, p2_b, ent_b, lat_b = self.forward_block_top2_entropy(
                            xt_batch, b, alpha_batch, cache,
                            latent=lat_cur, n_loops=n_loops, hooks=hooks, noise_generator=gen,
                        )
                    else:
                        id1_b, p1_b, ent_b, lat_b = self.forward_block_top1_entropy(
                            xt_batch, b, alpha_batch, cache,
                            latent=lat_cur, n_loops=n_loops, hooks=hooks, noise_generator=gen,
                        )
                        id2_b = id1_b
                        p2_b = torch.zeros_like(p1_b)
                    stats.forward_passes += 1

                    id1_cpu = id1_b.tolist()
                    p1_cpu = p1_b.tolist()
                    ent_cpu = ent_b.tolist()
                    open_list = (valid & ~frozen).tolist()

                    u = 0
                    accepted_extra = 0
                    while n_open > 0:
                        row_p1 = p1_cpu[u]
                        best_pos = -1
                        best_sc = -1e30
                        for pos_i in range(B_sz):
                            if open_list[pos_i]:
                                sc = row_p1[pos_i]
                                if sc > best_sc:
                                    best_sc = sc
                                    best_pos = pos_i
                        best_tok = id1_cpu[u][best_pos]

                        hit = children[u].get((best_pos, best_tok))
                        if hit is not None:
                            nxt, edge_kind = hit
                            xt[0, best_pos] = best_tok
                            frozen[best_pos] = True
                            open_list[best_pos] = False
                            step += 1
                            n_open -= 1
                            accepted_extra += 1
                            if edge_kind == "spine":
                                stats.spine_hits += 1
                            elif edge_kind == "order_dag":
                                stats.order_dag_hits += 1
                            elif edge_kind == "recombine":
                                stats.order_recombine_hits += 1
                            elif edge_kind == "token_branch":
                                stats.token_branch_hits += 1
                            u = nxt
                            continue

                        if tau_of > 0.0 and children[u]:
                            row_id1 = id1_cpu[u]
                            row_ent = ent_cpu[u]
                            best_of = None
                            best_of_sc = -1e30
                            for (c_pos, c_tok), (nxt, _knd) in children[u].items():
                                if open_list[c_pos] and row_id1[c_pos] == c_tok:
                                    if row_ent[c_pos] <= tau_of and (best_sc - row_p1[c_pos]) <= max_gap:
                                        if row_p1[c_pos] > best_of_sc:
                                            best_of_sc = row_p1[c_pos]
                                            best_of = (c_pos, c_tok, nxt)
                            if best_of is not None:
                                c_pos, c_tok, nxt = best_of
                                xt[0, c_pos] = c_tok
                                frozen[c_pos] = True
                                open_list[c_pos] = False
                                step += 1
                                n_open -= 1
                                accepted_extra += 1
                                stats.of_hits += 1
                                u = nxt
                                continue
                        break

                    stats.verify_iters += 1
                    stats.total_accepted += n_free + accepted_extra
                    if n_open <= 0:
                        break

                    d1_cur = id1_b[u]
                    p1_cur = p1_b[u]
                    d2_cur = id2_b[u]
                    p2_cur = p2_b[u]
                    ent_cur = ent_b[u]
                    lat_cur = lat_b[u : u + 1]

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
        steps_per_block: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        gamma: Optional[float] = None,
        min_shift: Optional[int] = None,
    ) -> Tuple[str, BasilGenStats]:
        """High-level prompt -> text generation helper matching official Rhine-AI-Lab/basil API."""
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
            steps_per_block=steps_per_block,
            temperature=temperature,
            top_p=top_p,
            gamma=gamma,
            min_shift=min_shift,
        )
        return self.tokenizer.decode(toks, skip_special_tokens=skip_special_tokens), stats

    @torch.no_grad()
    def generate_batched(
        self,
        prompts: Sequence[str | List[int]],
        *,
        max_new_tokens: int = 256,
        mode: str = "eb_t030",
        bs: Optional[int] = None,
        n_loops: Optional[int] = None,
        think: bool = True,
        max_seq: Optional[int] = None,
        seed: Optional[int] = None,
        skip_special_tokens: bool = False,
        hooks: Optional[DeliHookBus] = None,
    ) -> Tuple[List[str], BasilBatchedStats]:
        """Continuous-batching variable-KV-len DUO block-diffusion engine on AMD XDNA2 NPU (bs=1..64).

        Matches Rhine-AI-Lab/basil ContinuousBatchedBasilEngine:
          - Each slot independently advances its own 32-token block (prefill / denoise / commit_kv)
            and refills from the prompt queue immediately upon EOS.
          - All `bs` slots share a single M = bs * 32 NPU GEMM dispatch per layer (`bs=8 -> M=256`,
            `bs=16 -> M=512` exact mm_rtm2_glu tile saturation) with 0 MiB GPU VRAM!
        """
        tau_map = {"stepwise": 0.0, "eb_t015": 0.15, "eb_t030": 0.30, "eb_t050": 0.50}
        if mode not in tau_map:
            raise ValueError(f"Unknown batched mode={mode!r}; valid: {sorted(tau_map)}")
        tau_eb = tau_map[mode]
        max_k = 1 if mode == "stepwise" else 8

        n_total = len(prompts)
        if n_total == 0:
            return [], BasilBatchedStats(0, mode, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)

        B_sz = self.block_size
        align_blk = B_sz if self.align_prompt_to_block else None
        encoded: List[List[int]] = [
            self.tokenizer.build_prompt(p, max_new_tokens, think=think, max_seq_len=self.max_seq_len, align_block=align_blk)
            if isinstance(p, str)
            else list(p)
            for p in prompts
        ]
        max_needed = max(len(p) + int(max_new_tokens) for p in encoded)
        eff_max_seq = ((max_needed + B_sz - 1) // B_sz) * B_sz if max_seq is None else ((int(max_seq) + B_sz - 1) // B_sz) * B_sz
        eff_max_seq = min(eff_max_seq, self.max_seq_len)
        for idx_p, p in enumerate(encoded):
            if len(p) >= eff_max_seq:
                raise ValueError(f"Prompt {idx_p} has length {len(p)} >= max_seq={eff_max_seq}; increase max_seq.")

        eff_bs = min(n_total, 8) if bs is None else max(1, min(int(bs), n_total))
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(int(seed))
        else:
            gen.seed()

        npu = self.use_npu
        stop_id = self.tokenizer.stop_id
        eos_id = self.tokenizer.eos_id
        b_cache = self.create_batched_cache(eff_bs, eff_max_seq, n_loops=n_loops)

        ts = torch.linspace(1.0, 0.0, B_sz + 1)
        alphas = self.alpha_t(ts)
        next_q = 0
        completed: List[Tuple[int, List[int]]] = []

        slot_qid = [-1] * eff_bs
        slot_state = ["idle"] * eff_bs
        slot_prompt: List[List[int]] = [[] for _ in range(eff_bs)]
        slot_p_blocks = [0] * eff_bs
        slot_cur_blk = [0] * eff_bs
        slot_end_pos = [0] * eff_bs
        slot_gen: List[List[int]] = [[] for _ in range(eff_bs)]

        xt_host = torch.full((eff_bs, B_sz), self.pad_token_id, dtype=torch.long)
        valid_mask = torch.zeros((eff_bs, B_sz), dtype=torch.bool)
        frozen_mask = torch.zeros((eff_bs, B_sz), dtype=torch.bool)
        n_comm = torch.zeros(eff_bs, dtype=torch.long)
        pos_buf = torch.zeros((eff_bs, B_sz), dtype=torch.long)
        sig_buf = torch.zeros((eff_bs,), dtype=torch.float32)
        lf_buf = torch.zeros((eff_bs, 1, 1), dtype=torch.float32)
        lat_buf = torch.zeros((eff_bs, B_sz, self.hidden_size), dtype=torch.float32)
        kv_lens_cpu = [0] * eff_bs
        wmask_cpu = [0] * eff_bs

        def init_denoise_block(i: int, blk: int) -> None:
            slot_state[i] = "denoise"
            slot_cur_blk[i] = blk
            lo = blk * B_sz
            p = slot_prompt[i]
            p_len = len(p)
            end_p = slot_end_pos[i]
            cols = torch.arange(lo, lo + B_sz)
            v = (cols >= p_len) & (cols < end_p)
            valid_mask[i] = v
            frozen_mask[i].zero_()
            n_comm[i] = 0
            noise = self._fresh_noise((B_sz,), gen)
            blk_toks = torch.full((B_sz,), self.pad_token_id, dtype=torch.long)
            if lo < p_len:
                take = min(B_sz, p_len - lo)
                blk_toks[:take] = torch.tensor(p[lo : lo + take], dtype=torch.long)
            xt_host[i] = torch.where(v, noise, blk_toks)
            lf_buf[i].zero_()

        def load_slot(i: int) -> None:
            nonlocal next_q
            if next_q >= n_total:
                slot_state[i] = "idle"
                slot_qid[i] = -1
                kv_lens_cpu[i] = 0
                wmask_cpu[i] = 0
                return
            qid = next_q
            next_q += 1
            p = encoded[qid]
            slot_qid[i] = qid
            slot_prompt[i] = p
            slot_gen[i] = []
            slot_p_blocks[i] = len(p) // B_sz
            slot_end_pos[i] = min(len(p) + int(max_new_tokens), eff_max_seq)
            slot_cur_blk[i] = 0
            kv_lens_cpu[i] = 0
            if slot_p_blocks[i] > 0:
                slot_state[i] = "prefill"
            else:
                init_denoise_block(i, 0)

        for i in range(eff_bs):
            load_slot(i)

        t0 = time.perf_counter()
        steady_t0: Optional[float] = None
        steady_t1: Optional[float] = None
        steady_tok = 0
        fwd_passes = 0

        while len(completed) < n_total:
            all_busy = all(st != "idle" for st in slot_state)
            any_den = any(st == "denoise" for st in slot_state)
            if all_busy and steady_t0 is None and any_den:
                steady_t0 = time.perf_counter()
            if not all_busy and steady_t0 is not None and steady_t1 is None:
                steady_t1 = time.perf_counter()

            for i in range(eff_bs):
                st = slot_state[i]
                if st == "prefill":
                    b = slot_cur_blk[i]
                    lo = b * B_sz
                    xt_host[i] = torch.tensor(slot_prompt[i][lo : lo + B_sz], dtype=torch.long)
                    pos_buf[i] = torch.arange(lo, lo + B_sz)
                    sig_buf[i] = 0.0
                    lf_buf[i].zero_()
                    wmask_cpu[i] = 1
                elif st == "commit_kv":
                    b = slot_cur_blk[i]
                    lo = b * B_sz
                    pos_buf[i] = torch.arange(lo, lo + B_sz)
                    sig_buf[i] = 0.0
                    lf_buf[i].zero_()
                    wmask_cpu[i] = 1
                elif st == "denoise":
                    b = slot_cur_blk[i]
                    lo = b * B_sz
                    pos_buf[i] = torch.arange(lo, lo + B_sz)
                    step_i = min(int(n_comm[i].item()), B_sz - 1)
                    sig_buf[i] = float(-torch.log(alphas[step_i].clamp(min=1e-12)).item())
                    wmask_cpu[i] = 0
                else:
                    pos_buf[i] = torch.arange(0, B_sz)
                    sig_buf[i] = 0.0
                    lf_buf[i].zero_()
                    wmask_cpu[i] = 0

            out_h, o_lat = self.forward_backbone(
                xt_host,
                pos_start=0,
                pos_ids=pos_buf,
                sigma=sig_buf,
                latent=lat_buf if (self.loophole and bool(lf_buf.any())) else None,
                latent_mask=lf_buf if self.loophole else None,
                batched_kv=(b_cache, kv_lens_cpu, wmask_cpu),
                n_loops=n_loops,
                hooks=hooks,
                use_npu=npu,
                noise_generator=gen,
            )
            fwd_passes += 1

            if any_den:
                o_drawn, o_scores, o_ent = self.store.lm_head_top1_entropy(out_h, use_npu=npu)
                open_m = valid_mask & (~frozen_mask)
                masked_s = o_scores.masked_fill(~open_m, float("-inf"))
                top1_p = masked_s.argmax(dim=1)
                cm = torch.zeros_like(frozen_mask)
                cm.scatter_(1, top1_p.unsqueeze(1), True)
                cm &= open_m
                if tau_eb > 0.0 and max_k > 1:
                    eb_ok = open_m & (o_ent <= tau_eb)
                    _, topk_idx = torch.topk(masked_s, k=min(max_k, B_sz), dim=1)
                    tkm = torch.zeros_like(frozen_mask)
                    tkm.scatter_(1, topk_idx, True)
                    cm |= (eb_ok & tkm)

                is_den = torch.tensor([st == "denoise" for st in slot_state], dtype=torch.bool)
                cm &= is_den.unsqueeze(1)
                xt_host = torch.where(cm, o_drawn, xt_host)
                frozen_mask |= cm
                delta_c = cm.sum(dim=1)
                n_comm += delta_c
                if steady_t0 is not None and steady_t1 is None:
                    steady_tok += int(delta_c.sum().item())
                lat_buf = torch.where(is_den.view(eff_bs, 1, 1), o_lat, lat_buf)
                lf_buf = torch.where(is_den.view(eff_bs, 1, 1), torch.ones_like(lf_buf), lf_buf)

            rem_open = (valid_mask & (~frozen_mask)).any(dim=1).tolist()
            for i in range(eff_bs):
                st = slot_state[i]
                if st == "prefill":
                    kv_lens_cpu[i] += B_sz
                    slot_cur_blk[i] += 1
                    if slot_cur_blk[i] >= slot_p_blocks[i]:
                        init_denoise_block(i, slot_cur_blk[i])
                elif st == "commit_kv":
                    kv_lens_cpu[i] += B_sz
                    init_denoise_block(i, slot_cur_blk[i] + 1)
                elif st == "denoise" and not rem_open[i]:
                    b = slot_cur_blk[i]
                    lo = b * B_sz
                    p_len = len(slot_prompt[i])
                    end_p = slot_end_pos[i]
                    start = max(p_len, lo) - lo
                    stop = min(end_p, lo + B_sz) - lo
                    toks = xt_host[i, start:stop].tolist()
                    hit_stop = next((idx_s for idx_s, tid in enumerate(toks) if tid in (stop_id, eos_id)), None)
                    if hit_stop is not None:
                        slot_gen[i].extend(toks[:hit_stop])
                        completed.append((slot_qid[i], slot_gen[i]))
                        load_slot(i)
                    else:
                        slot_gen[i].extend(toks)
                        if lo + B_sz >= end_p:
                            completed.append((slot_qid[i], slot_gen[i]))
                            load_slot(i)
                        else:
                            slot_state[i] = "commit_kv"

        elapsed_s = time.perf_counter() - t0
        if steady_t0 is not None and steady_t1 is None:
            steady_t1 = time.perf_counter()

        completed.sort(key=lambda x: x[0])
        tot_tok = sum(len(g) for _, g in completed)
        texts = [self.tokenizer.decode(g, skip_special_tokens=skip_special_tokens) for _, g in completed]
        sys_tps = tot_tok / max(elapsed_s, 1e-6)
        steady_s = (steady_t1 - steady_t0) if (steady_t0 is not None and steady_t1 is not None and steady_t1 > steady_t0) else elapsed_s
        steady_sys_tps = steady_tok / max(steady_s, 1e-6) if steady_tok > 0 else sys_tps
        stats = BasilBatchedStats(
            bs=eff_bs,
            mode=mode,
            n_prompts=len(completed),
            total_tokens=tot_tok,
            forward_passes=fwd_passes,
            elapsed_s=elapsed_s,
            sys_tps=sys_tps,
            steady_sys_tps=steady_sys_tps,
            per_req_tps=steady_sys_tps / eff_bs,
        )
        return texts, stats

    def close(self) -> None:
        self.store.close()


# Explicit alias for discoverability as a DUO block-diffusion runner
BasilDuoNPURunner = BasilNPURunner
