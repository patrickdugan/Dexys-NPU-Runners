"""AMD Ryzen AI XDNA2 NPU runner & converter for QWEN-GIMME (Qwen3.5 hybrid GatedDeltaNet + FullAttn).

Supports stock (`Q0`), flat recurrent (`Q1`), and nested recurrent (`Q2`) schedules on BOTH:
  - `Qwen/Qwen3.5-0.8B` (24 physical blocks: Q0=24v, Q1=44v flat, Q2=44v nested)
  - `Qwen/Qwen3.5-4B`   (32 physical blocks: Q0=32v, Q1=68v flat, Q2=68v nested)

Architecture & XDNA2 mapping (0 MiB discrete GPU VRAM, < 1 host CPU core):
  - Every large linear projection (in_proj_qkv+in_proj_z, out_proj, q_proj+k_proj+v_proj, o_proj,
    SwiGLU gate_proj+up_proj, down_proj, and tied 248,320-vocab lm_head) is 100% 512-aligned and
    dispatched directly on XDNA2 `mm_rtm2_glu` Q4_K resident BOs (~4 NPU launches per layer visit!).
  - Compact per-head scalars (`in_proj_a`, `in_proj_b`, `conv1d.weight`, `A_log`, `dt_bias`,
    zero-centered `Qwen3_5RMSNorm` weights, and `Qwen3_5RMSNormGated` weights) stay in exact FP32.
  - Exact visit-indexed hybrid cache (`Qwen35VisitCache`): every logical visit owns an independent
    KV cache slot (`full_attention`) or `(conv_state, recurrent_state)` slot (`linear_attention`),
    matching `RecurrentQwen35ForCausalLM` + `VisitIndexedHybridCache` mathematically.
"""
from __future__ import annotations

import json
import shutil
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.q4_1 import pack_q4_1_nx, reorder_q4_1_for_dequant
from npu_deli.weights import DeliWeightStore
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


# ---------------------------------------------------------------------------
# QWEN-GIMME Loop Schedule Algebra (LSA) helpers
# ---------------------------------------------------------------------------

STAGE_BLOCKS_24L: Dict[str, Tuple[int, ...]] = {
    "P4": tuple(range(0, 4)),
    "A4": tuple(range(4, 8)),
    "B4": tuple(range(8, 12)),
    "M4": tuple(range(12, 16)),
    "C8": tuple(range(16, 24)),
}

STAGE_BLOCKS_32L: Dict[str, Tuple[int, ...]] = {
    "P4": tuple(range(0, 4)),
    "A8": tuple(range(4, 12)),
    "B8": tuple(range(12, 20)),
    "M4": tuple(range(20, 24)),
    "C8": tuple(range(24, 32)),
}


def build_gimme_physical_order(
    arm: str,
    num_layers: int = 24,
    d_in: Optional[int] = None,
    d_out: Optional[int] = None,
) -> Tuple[int, ...]:
    """Build exact physical block execution order for Q0 (stock), Q1 (flat), or Q2 (nested)."""
    arm_u = arm.upper().strip()
    if num_layers == 24:
        p, a, b, m, c = (
            STAGE_BLOCKS_24L["P4"],
            STAGE_BLOCKS_24L["A4"],
            STAGE_BLOCKS_24L["B4"],
            STAGE_BLOCKS_24L["M4"],
            STAGE_BLOCKS_24L["C8"],
        )
    elif num_layers == 32:
        p, a, b, m, c = (
            STAGE_BLOCKS_32L["P4"],
            STAGE_BLOCKS_32L["A8"],
            STAGE_BLOCKS_32L["B8"],
            STAGE_BLOCKS_32L["M4"],
            STAGE_BLOCKS_32L["C8"],
        )
    else:
        raise ValueError(f"Unsupported num_layers={num_layers}; expected 24 (0.8B) or 32 (4B)")

    if arm_u == "Q0":
        din = 1 if d_in is None else int(d_in)
        dout = 1 if d_out is None else int(d_out)
        if din == 1 and dout == 1:
            return tuple(range(num_layers))
        return p + a * (din * dout) + b * dout + m * dout + c

    din = 2 if d_in is None else int(d_in)
    dout = 2 if d_out is None else int(d_out)
    if arm_u == "Q1":
        # Flat: P A^(d_in*d_out) B^d_out M^d_out C
        return p + a * (din * dout) + b * dout + m * dout + c
    if arm_u == "Q2":
        # Nested: P ((A^d_in) B M)^d_out C
        return p + (a * din + b + m) * dout + c
    raise ValueError(f"Unknown QWEN-GIMME arm {arm!r}; expected Q0, Q1, or Q2")


# ---------------------------------------------------------------------------
# Exact Qwen3.5 math primitives (verified against transformers.models.qwen3_5)
# ---------------------------------------------------------------------------

def _rmsnorm_zero_centered(x: torch.Tensor, w_plus_one: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3_5RMSNorm: (x / rms(x)) * (1.0 + weight), computed in FP32."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w_plus_one


def _rmsnorm_gated(x: torch.Tensor, w: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3_5RMSNormGated: (w * rmsnorm(x)) * silu(gate), computed in FP32."""
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w
    return normed * F.silu(gate.float())


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_partial_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3.5 partial RoPE on leading `rotary_dim` channels (`q, k`: `[B, H, S, D]`)."""
    cos_u = cos.unsqueeze(1)  # [B, 1, S, rotary_dim]
    sin_u = sin.unsqueeze(1)
    rotary_dim = cos_u.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos_u) + (_rotate_half(q_rot) * sin_u)
    k_embed = (k_rot * cos_u) + (_rotate_half(k_rot) * sin_u)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


def _chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact FP32 chunked GatedDeltaNet rule matching `modeling_qwen3_5.torch_chunk_gated_delta_rule`."""
    batch_size, seq_len, num_k_heads, head_k_dim = key.shape
    num_v_heads, head_v_dim = value.shape[-2:]
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q = query.transpose(1, 2).float().contiguous()  # [B, H, S, K]
    k = key.transpose(1, 2).float().contiguous()
    v = value.transpose(1, 2).float().contiguous()  # [B, H, S, V]
    b = beta.transpose(1, 2).float().contiguous()   # [B, H, S]
    decay = g.transpose(1, 2).float().contiguous()  # [B, H, S]

    q = _l2norm(q, dim=-1, eps=1e-6) * (head_k_dim ** -0.5)
    k = _l2norm(k, dim=-1, eps=1e-6)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        q = F.pad(q, (0, 0, 0, pad_size))
        k = F.pad(k, (0, 0, 0, pad_size))
        v = F.pad(v, (0, 0, 0, pad_size))
        b = F.pad(b, (0, pad_size))
        decay = F.pad(decay, (0, pad_size))

    total_len = seq_len + pad_size
    num_chunks = total_len // chunk_size

    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)

    q = q.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    k = k.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    k_beta = k_beta.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_k_dim)
    v_beta = v_beta.reshape(batch_size, num_v_heads, num_chunks, chunk_size, head_v_dim)
    decay = decay.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

    strictly_upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper, float("-inf")).exp()

    ut_system = (k_beta @ k.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (q @ k.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    if initial_state is None:
        state = torch.zeros((batch_size, num_v_heads, head_k_dim, head_v_dim), dtype=torch.float32)
    else:
        state = initial_state.float().clone()
    out = torch.empty_like(new_values)

    q = q * cum_decay.exp().unsqueeze(-1)
    k = k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        inter_chunk = q[:, :, i] @ state
        out[:, :, i] = inter_chunk + intra_chunk_attn[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(batch_size, num_v_heads, total_len, head_v_dim)[:, :, :seq_len]
    out = out.transpose(1, 2).contiguous()
    return out, (state if output_final_state else None)


def _step_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast exact single-token (`S == 1`) GatedDeltaNet step using batched matmuls."""
    # Inputs: query [B, 1, Hk, K], key [B, 1, Hk, K], value [B, 1, Hv, V], g/beta [B, 1, Hv]
    batch_size, _, num_k_heads, head_k_dim = key.shape
    num_v_heads, head_v_dim = value.shape[-2:]
    q_t = query[:, 0].float()
    k_t = key[:, 0].float()
    v_t = value[:, 0].float()
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        q_t = q_t.repeat_interleave(rep, dim=1)
        k_t = k_t.repeat_interleave(rep, dim=1)

    q_t = _l2norm(q_t, dim=-1, eps=1e-6) * (head_k_dim ** -0.5)
    k_t = _l2norm(k_t, dim=-1, eps=1e-6)
    decay_t = g[:, 0].float().exp()[..., None, None]  # [B, Hv, 1, 1]
    beta_t = beta[:, 0].float().unsqueeze(-1)         # [B, Hv, 1]

    if state is None:
        state = torch.zeros((batch_size, num_v_heads, head_k_dim, head_v_dim), dtype=torch.float32)

    state.mul_(decay_t)
    # kv_mem = k_t^T @ S -> [B, Hv, 1, K] @ [B, Hv, K, V] -> [B, Hv, V]
    kv_mem = torch.matmul(k_t.unsqueeze(-2), state).squeeze(-2)
    delta = (v_t - kv_mem) * beta_t
    state.add_(k_t.unsqueeze(-1) * delta.unsqueeze(-2))
    out_t = torch.matmul(q_t.unsqueeze(-2), state).squeeze(-2)  # [B, Hv, V]
    return out_t.unsqueeze(1), state


# ---------------------------------------------------------------------------
# Visit-indexed hybrid cache & telemetry
# ---------------------------------------------------------------------------

@dataclass
class Qwen35VisitCache:
    """Visit-indexed hybrid KV + GatedDeltaNet cache matching VisitIndexedHybridCache."""

    arm: str
    physical_order: Tuple[int, ...]
    kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    conv_states: Dict[int, torch.Tensor] = field(default_factory=dict)
    recurrent_states: Dict[int, torch.Tensor] = field(default_factory=dict)
    seen_tokens: int = 0


@dataclass
class Qwen35GimmeGenStats:
    arm: str
    num_visits: int
    prompt_tokens: int
    generated_tokens: int
    prefill_s: float
    decode_s: float
    npu_dispatches: int

    @property
    def prefill_tps(self) -> float:
        return self.prompt_tokens / max(self.prefill_s, 1e-6)

    @property
    def decode_tps(self) -> float:
        return self.generated_tokens / max(self.decode_s, 1e-6)


# ---------------------------------------------------------------------------
# Local Qwen3.5 / QWEN-GIMME safetensors -> Compact Q4_1/Q8_0 NPU Converter
# ---------------------------------------------------------------------------

def _pack_embed_q8_0(w: torch.Tensor, group_size: int = 32) -> Tuple[np.ndarray, np.ndarray, float]:
    vocab, hidden = w.shape
    assert hidden % group_size == 0
    n_groups = hidden // group_size
    q_out = np.empty((vocab, hidden), dtype=np.int8)
    s_out = np.empty((vocab, n_groups), dtype=np.float16)
    sq_err = 0.0
    sq_ref = 0.0
    chunk = 8192
    for r0 in range(0, vocab, chunk):
        r1 = min(r0 + chunk, vocab)
        wf = w[r0:r1].to(torch.float32).reshape(r1 - r0, n_groups, group_size)
        amax = wf.abs().amax(dim=-1)
        scale = (amax / 127.0).clamp(min=1e-12).to(torch.float16).to(torch.float32)
        q = torch.clamp(torch.round(wf / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
        w_hat = q.to(torch.float32) * scale.unsqueeze(-1)
        diff = wf - w_hat
        sq_err += float((diff * diff).sum().item())
        sq_ref += float((wf * wf).sum().item())
        q_out[r0:r1] = q.reshape(r1 - r0, hidden).numpy()
        s_out[r0:r1] = scale.to(torch.float16).numpy()
    rel_l2 = (sq_err ** 0.5) / max(sq_ref ** 0.5, 1e-12)
    return q_out, s_out, rel_l2


def _decode_st_tensor(raw: bytes, shape: List[int], dtype_str: str) -> torch.Tensor:
    if dtype_str == "BF16":
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
    if dtype_str == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).copy()
        return torch.from_numpy(arr).to(torch.float32).reshape(shape)
    if dtype_str == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
        return torch.from_numpy(arr).reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")


def _canonical_qwen35_key(raw_name: str) -> Optional[str]:
    """Normalize both exported QWEN-GIMME (`model.*`) and multimodal HF (`model.language_model.*`) keys."""
    if raw_name.startswith("model.visual.") or raw_name.startswith("visual.") or raw_name.startswith("mtp."):
        return None
    if raw_name.startswith("model.language_model."):
        return "model." + raw_name[len("model.language_model."):]
    if raw_name.startswith("language_model."):
        return "model." + raw_name[len("language_model."):]
    return raw_name


def convert_qwen35_gimme_checkpoint(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    tokenizer_dir: Optional[str | Path] = None,
    arm_override: Optional[str] = None,
    force: bool = False,
) -> Path:
    """Convert a local Qwen3.5 or exported QWEN-GIMME safetensors checkpoint -> compact Q4_1/Q8_0 NPU folder."""
    src = Path(src_dir).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not force:
        print(f"[qwen35-gimme-conv] Already converted at {out} (use force=True to reconvert)", flush=True)
        return out

    # 1. Normalize config.json (unwrap text_config if multimodal HF checkpoint)
    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    text_cfg = dict(raw_cfg["text_config"]) if "text_config" in raw_cfg else dict(raw_cfg)
    (out / "config.json").write_text(json.dumps(text_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 2. Copy or synthesize checkpoint_manifest.json (schedule metadata)
    src_ckpt_man = src / "checkpoint_manifest.json"
    if src_ckpt_man.exists():
        ckpt_man = json.loads(src_ckpt_man.read_text(encoding="utf-8"))
        if arm_override is not None:
            n_layers = int(text_cfg["num_hidden_layers"])
            order = list(build_gimme_physical_order(arm_override, num_layers=n_layers))
            ckpt_man["schedule"] = {
                "arm": arm_override.upper(),
                "num_physical_layers": n_layers,
                "num_visits": len(order),
                "physical_order": order,
            }
        (out / "checkpoint_manifest.json").write_text(
            json.dumps(ckpt_man, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        n_layers = int(text_cfg["num_hidden_layers"])
        arm = (arm_override or "Q0").upper()
        order = list(build_gimme_physical_order(arm, num_layers=n_layers))
        ckpt_man = {
            "schema": "QWEN-GIMME-01/checkpoint_manifest/v1",
            "base_model_repo": "Qwen/Qwen3.5-0.8B" if n_layers == 24 else "Qwen/Qwen3.5-4B",
            "tied_word_embeddings": bool(text_cfg.get("tie_word_embeddings", True)),
            "schedule": {
                "arm": arm,
                "num_physical_layers": n_layers,
                "num_visits": len(order),
                "physical_order": order,
            },
        }
        (out / "checkpoint_manifest.json").write_text(
            json.dumps(ckpt_man, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    # 3. Copy tokenizer files
    tok_src = Path(tokenizer_dir).expanduser().resolve() if tokenizer_dir is not None else src
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        for cand in (src / fn, tok_src / fn):
            if cand.is_file():
                shutil.copy2(cand, out / fn)
                break

    # 4. Locate safetensors shards
    idx_file = src / "model.safetensors.index.json"
    if idx_file.is_file():
        idx_json = json.loads(idx_file.read_text(encoding="utf-8"))
        shard_paths = [src / sf for sf in sorted(set(idx_json["weight_map"].values()))]
    elif (src / "model.safetensors").is_file():
        shard_paths = [src / "model.safetensors"]
    else:
        shard_paths = sorted(src.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {src}")

    entries: List[Tuple[str, Path, int, int, List[int], str]] = []
    for sp in shard_paths:
        with open(sp, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hl).decode("utf-8"))
        data_base = 8 + hl
        for raw_name, meta in hdr.items():
            if raw_name == "__metadata__":
                continue
            canon = _canonical_qwen35_key(raw_name)
            if canon is None:
                continue
            b0, b1 = meta["data_offsets"]
            entries.append((canon, sp, data_base + b0, b1 - b0, meta["shape"], meta["dtype"]))
    entries.sort(key=lambda x: (str(x[1]), x[2]))

    weights_bin_path = out / "weights_q4_1.bin"
    embed_q_path = out / "embed_q8_0.bin"
    embed_s_path = out / "embed_q8_0_scales.bin"
    scalars_path = out / "scalars.pt"

    q4_meta: Dict[str, dict] = {}
    scalars: Dict[str, torch.Tensor] = {}
    embed_meta: dict = {}
    rel_l2_list: List[float] = []
    bin_offset = 0
    total_src_bytes = 0
    t_start = time.perf_counter()

    has_explicit_lm_head = any(e[0] == "lm_head.weight" for e in entries)
    tie_emb = bool(text_cfg.get("tie_word_embeddings", True))

    def _pack_q4(name: str, t_mat: torch.Tensor, f_bin) -> None:
        nonlocal bin_offset
        N, K = int(t_mat.shape[0]), int(t_mat.shape[1])
        assert N % 128 == 0 and K % 512 == 0, f"Expected 128/512-aligned matrix for {name}, got {[N, K]}"
        blocks, rel = pack_q4_1_nx(t_mat)
        reordered = reorder_q4_1_for_dequant(blocks, vertical_blocks=2, interleave_bytes=0)
        f_bin.write(reordered.tobytes())
        q4_meta[name] = {
            "shape": [N, K],
            "offset": bin_offset,
            "nbytes": int(reordered.nbytes),
            "rel_l2": round(rel, 6),
        }
        bin_offset += int(reordered.nbytes)
        rel_l2_list.append(rel)

    print(f"[qwen35-gimme-conv] Converting {len(entries)} text tensors from {src.name} -> {out}...", flush=True)
    open_files: Dict[Path, Any] = {}
    try:
        with open(weights_bin_path, "wb") as f_bin:
            for idx, (canon, sp, b0, nbytes, shape, dtype_str) in enumerate(entries, 1):
                fh = open_files.get(sp)
                if fh is None:
                    fh = open(sp, "rb")
                    open_files[sp] = fh
                fh.seek(b0)
                raw = fh.read(nbytes)
                total_src_bytes += len(raw)
                t = _decode_st_tensor(raw, shape, dtype_str)

                if canon == "model.embed_tokens.weight":
                    q_arr, s_arr, rel_e = _pack_embed_q8_0(t, group_size=32)
                    embed_q_path.write_bytes(q_arr.tobytes())
                    embed_s_path.write_bytes(s_arr.tobytes())
                    embed_meta = {
                        "shape": shape,
                        "group_size": 32,
                        "q_bytes": int(q_arr.nbytes),
                        "s_bytes": int(s_arr.nbytes),
                        "rel_l2": round(rel_e, 6),
                    }
                    if tie_emb and not has_explicit_lm_head:
                        _pack_q4("lm_head.weight", t, f_bin)
                    print(
                        f"  [{idx:3d}/{len(entries)}] embed_tokens {shape} -> Q8_0 (rel={rel_e:.5f})"
                        + (" + tied lm_head Q4_1" if (tie_emb and not has_explicit_lm_head) else ""),
                        flush=True,
                    )
                elif t.ndim == 2 and shape[0] >= 512 and shape[0] % 128 == 0 and shape[1] % 512 == 0:
                    _pack_q4(canon, t, f_bin)
                    if idx % 30 == 0 or idx == len(entries):
                        f_bin.flush()
                        print(
                            f"  [{idx:3d}/{len(entries)}] {canon} {shape} -> Q4_1 (rel={rel_l2_list[-1]:.4f})",
                            flush=True,
                        )
                else:
                    # Exact FP32 for norms, conv1d, in_proj_a/b, A_log, dt_bias
                    scalars[canon] = t.to(torch.float32).contiguous()
    finally:
        for fh in open_files.values():
            fh.close()

    torch.save(scalars, scalars_path)
    elapsed = time.perf_counter() - t_start
    total_disk = (
        weights_bin_path.stat().st_size
        + embed_q_path.stat().st_size
        + embed_s_path.stat().st_size
        + scalars_path.stat().st_size
    )
    manifest = {
        "model_key": out.name,
        "arch": "qwen35_gimme",
        "source_dir": src.name,
        "format": "xdna2_deli_q4_1_v1",
        "schedule": ckpt_man.get("schedule", {}),
        "quant_stats": {
            "num_q4_matrices": len(q4_meta),
            "mean_rel_l2": round(float(np.mean(rel_l2_list)), 6),
            "max_rel_l2": round(float(np.max(rel_l2_list)), 6),
            "weights_q4_1_bytes": bin_offset,
            "total_disk_bytes": total_disk,
            "source_tensor_bytes": total_src_bytes,
            "conversion_seconds": round(elapsed, 2),
        },
        "embed_q8_0": embed_meta,
        "scalars_keys": sorted(scalars.keys()),
        "q4_matrices": q4_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[qwen35-gimme-conv] DONE {out.name} in {elapsed:.1f}s! "
        f"Disk={total_disk/1e6:.1f} MB (mean Q4_1 rel_l2={manifest['quant_stats']['mean_rel_l2']:.5f})",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# AMD XDNA2 NPU Runner for Qwen3.5 / QWEN-GIMME (Q0 / Q1 / Q2)
# ---------------------------------------------------------------------------

class Qwen35GimmeNPURunner:
    """Deli-sliced AMD Ryzen AI XDNA2 NPU runner for Qwen3.5 hybrid GatedDeltaNet + FullAttn."""

    def __init__(
        self,
        model_dir: str | Path,
        backend: Optional[Xdna2DeliBackend] = None,
        *,
        use_npu: bool = True,
        fast_mode: bool = True,
        arm: Optional[str] = None,
        physical_order: Optional[Sequence[int]] = None,
        cpu_threads: int = 1,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.use_npu = bool(use_npu and backend is not None)
        self.backend = backend
        self.fast_mode = bool(fast_mode)

        if self.fast_mode and self.use_npu:
            configure_low_cpu_host(cpu_threads)

        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.config: Dict[str, Any] = dict(raw_cfg["text_config"]) if "text_config" in raw_cfg else dict(raw_cfg)

        self.num_layers = int(self.config["num_hidden_layers"])
        self.hidden_size = int(self.config["hidden_size"])
        self.intermediate_size = int(self.config["intermediate_size"])
        self.vocab_size = int(self.config["vocab_size"])
        self.rms_norm_eps = float(self.config.get("rms_norm_eps", 1e-6))
        self.layer_types: List[str] = list(self.config["layer_types"])

        # Full attention geometry
        self.num_heads = int(self.config["num_attention_heads"])
        self.num_kv_heads = int(self.config["num_key_value_heads"])
        self.head_dim = int(self.config["head_dim"])
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.attn_scale = self.head_dim ** -0.5

        # Partial RoPE geometry
        rope_params = dict(self.config.get("rope_parameters") or {})
        self.rope_theta = float(rope_params.get("rope_theta", 10_000_000.0))
        self.partial_rotary_factor = float(rope_params.get("partial_rotary_factor", 0.25))
        self.rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        self._inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
        )

        # Linear attention (GatedDeltaNet) geometry
        self.linear_num_k_heads = int(self.config["linear_num_key_heads"])
        self.linear_num_v_heads = int(self.config["linear_num_value_heads"])
        self.linear_head_k_dim = int(self.config["linear_key_head_dim"])
        self.linear_head_v_dim = int(self.config["linear_value_head_dim"])
        self.linear_key_dim = self.linear_num_k_heads * self.linear_head_k_dim
        self.linear_value_dim = self.linear_num_v_heads * self.linear_head_v_dim
        self.conv_kernel_size = int(self.config.get("linear_conv_kernel_dim", 4))

        # Resolve execution schedule (checkpoint_manifest.json or explicit arm override)
        ckpt_man_path = self.model_dir / "checkpoint_manifest.json"
        ckpt_sched: Dict[str, Any] = {}
        if ckpt_man_path.is_file():
            ckpt_sched = json.loads(ckpt_man_path.read_text(encoding="utf-8")).get("schedule", {})

        if physical_order is not None:
            self.physical_order = tuple(int(i) for i in physical_order)
            self.arm = (arm or ckpt_sched.get("arm") or "CUSTOM").upper()
        elif arm is not None:
            self.arm = arm.upper().strip()
            self.physical_order = build_gimme_physical_order(self.arm, num_layers=self.num_layers)
        elif ckpt_sched.get("physical_order"):
            self.arm = str(ckpt_sched.get("arm", "Q0")).upper()
            self.physical_order = tuple(int(i) for i in ckpt_sched["physical_order"])
        else:
            self.arm = "Q0"
            self.physical_order = tuple(range(self.num_layers))

        # Pre-fuse projections + SwiGLU directly on XDNA2 mm_rtm2_glu!
        fused_groups: List[List[str]] = []
        glu_pairs: List[Tuple[str, str]] = []
        for i in range(self.num_layers):
            lt = self.layer_types[i]
            if lt == "linear_attention":
                fused_groups.append([
                    f"model.layers.{i}.linear_attn.in_proj_qkv.weight",
                    f"model.layers.{i}.linear_attn.in_proj_z.weight",
                ])
            elif lt == "full_attention":
                fused_groups.append([
                    f"model.layers.{i}.self_attn.q_proj.weight",
                    f"model.layers.{i}.self_attn.k_proj.weight",
                    f"model.layers.{i}.self_attn.v_proj.weight",
                ])
            glu_pairs.append((
                f"model.layers.{i}.mlp.gate_proj.weight",
                f"model.layers.{i}.mlp.up_proj.weight",
            ))

        self.store = DeliWeightStore(
            self.model_dir,
            backend=backend if self.use_npu else None,
            preload_npu_bos=self.use_npu,
            preload_fused_groups=fused_groups if self.use_npu else None,
            preload_glu_pairs=glu_pairs if self.use_npu else None,
        )

        # Precompute FP32 scalar buffers (zero per-step allocation / dtype conversion!)
        sc = self.store.scalars
        self._final_norm_w1 = 1.0 + sc["model.norm.weight"].float()
        self._layer_in_norm_w1: List[torch.Tensor] = []
        self._layer_post_norm_w1: List[torch.Tensor] = []
        self._q_norm_w1: Dict[int, torch.Tensor] = {}
        self._k_norm_w1: Dict[int, torch.Tensor] = {}
        self._lin_a_w: Dict[int, torch.Tensor] = {}
        self._lin_b_w: Dict[int, torch.Tensor] = {}
        self._lin_conv_w: Dict[int, torch.Tensor] = {}      # [C, 1, K]
        self._lin_conv_w_2d: Dict[int, torch.Tensor] = {}   # [1, C, K] for fast S==1 dot
        self._lin_neg_exp_a: Dict[int, torch.Tensor] = {}   # -exp(A_log) [Hv]
        self._lin_dt_bias: Dict[int, torch.Tensor] = {}     # [Hv]
        self._lin_norm_w: Dict[int, torch.Tensor] = {}      # [Dv] (NOT 1+w!)

        for i in range(self.num_layers):
            self._layer_in_norm_w1.append(1.0 + sc[f"model.layers.{i}.input_layernorm.weight"].float())
            self._layer_post_norm_w1.append(1.0 + sc[f"model.layers.{i}.post_attention_layernorm.weight"].float())
            if self.layer_types[i] == "full_attention":
                self._q_norm_w1[i] = 1.0 + sc[f"model.layers.{i}.self_attn.q_norm.weight"].float()
                self._k_norm_w1[i] = 1.0 + sc[f"model.layers.{i}.self_attn.k_norm.weight"].float()
            else:
                self._lin_a_w[i] = sc[f"model.layers.{i}.linear_attn.in_proj_a.weight"].float().contiguous()
                self._lin_b_w[i] = sc[f"model.layers.{i}.linear_attn.in_proj_b.weight"].float().contiguous()
                cw = sc[f"model.layers.{i}.linear_attn.conv1d.weight"].float().contiguous()
                self._lin_conv_w[i] = cw
                self._lin_conv_w_2d[i] = cw.squeeze(1).unsqueeze(0).contiguous()  # [1, C, K]
                self._lin_neg_exp_a[i] = -sc[f"model.layers.{i}.linear_attn.A_log"].float().exp().contiguous()
                self._lin_dt_bias[i] = sc[f"model.layers.{i}.linear_attn.dt_bias"].float().contiguous()
                self._lin_norm_w[i] = sc[f"model.layers.{i}.linear_attn.norm.weight"].float().contiguous()

    def allocate_cache(self) -> Qwen35VisitCache:
        return Qwen35VisitCache(arm=self.arm, physical_order=self.physical_order)

    def _rope_cos_sin(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # positions: [B, S] -> freqs: [B, S, rotary_dim // 2] -> cos/sin: [B, S, rotary_dim]
        freqs = positions.float().unsqueeze(-1) * self._inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    def _linear(self, name: str, x: torch.Tensor, use_npu: bool) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = x2d.shape[0]
        if not use_npu or M <= 512:
            return self.store.linear(x, name, use_npu=use_npu).float()
        parts = [
            self.store.linear(x2d[s0 : min(s0 + 512, M)], name, use_npu=True).float()
            for s0 in range(0, M, 512)
        ]
        return torch.cat(parts, dim=0).reshape(*orig_shape[:-1], -1)

    def _linear_multi(self, names: List[str], x: torch.Tensor, use_npu: bool) -> List[torch.Tensor]:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = x2d.shape[0]
        if not use_npu or M <= 512:
            return [y.float() for y in self.store.linear_multi(x, names, use_npu=use_npu)]
        buckets: List[List[torch.Tensor]] = [[] for _ in names]
        for s0 in range(0, M, 512):
            ys = self.store.linear_multi(x2d[s0 : min(s0 + 512, M)], names, use_npu=True)
            for j, y in enumerate(ys):
                buckets[j].append(y.float())
        return [torch.cat(b, dim=0).reshape(*orig_shape[:-1], -1) for b in buckets]

    def _swiglu(self, layer_idx: int, x: torch.Tensor, use_npu: bool) -> torch.Tensor:
        g_name = f"model.layers.{layer_idx}.mlp.gate_proj.weight"
        u_name = f"model.layers.{layer_idx}.mlp.up_proj.weight"
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = x2d.shape[0]
        if not use_npu or M <= 512:
            return self.store.linear_glu(x, g_name, u_name, use_npu=use_npu).float()
        parts = [
            self.store.linear_glu(x2d[s0 : min(s0 + 512, M)], g_name, u_name, use_npu=True).float()
            for s0 in range(0, M, 512)
        ]
        return torch.cat(parts, dim=0).reshape(*orig_shape[:-1], -1)

    def _run_full_attention(
        self,
        h_norm: torch.Tensor,
        layer_idx: int,
        visit_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[Qwen35VisitCache],
        use_npu: bool,
    ) -> torch.Tensor:
        B, S, _ = h_norm.shape
        q_raw, k, v = self._linear_multi(
            [
                f"model.layers.{layer_idx}.self_attn.q_proj.weight",
                f"model.layers.{layer_idx}.self_attn.k_proj.weight",
                f"model.layers.{layer_idx}.self_attn.v_proj.weight",
            ],
            h_norm,
            use_npu=use_npu,
        )
        # Qwen3.5 interleaved per-head (query, attn_output_gate)
        q, gate = torch.chunk(q_raw.view(B, S, self.num_heads, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(B, S, self.num_heads * self.head_dim)

        q = _rmsnorm_zero_centered(q, self._q_norm_w1[layer_idx], self.rms_norm_eps).transpose(1, 2)
        k = _rmsnorm_zero_centered(
            k.view(B, S, self.num_kv_heads, self.head_dim), self._k_norm_w1[layer_idx], self.rms_norm_eps
        ).transpose(1, 2)
        v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_partial_rotary_pos_emb(q, k, cos, sin)

        if cache is not None:
            if visit_idx in cache.kv:
                pk, pv = cache.kv[visit_idx]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            cache.kv[visit_idx] = (k, v)

        k_att = k.repeat_interleave(self.kv_groups, dim=1) if self.kv_groups > 1 else k
        v_att = v.repeat_interleave(self.kv_groups, dim=1) if self.kv_groups > 1 else v

        Sq, Sk = q.shape[2], k_att.shape[2]
        if Sq == Sk:
            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(Sq > 1), scale=self.attn_scale)
        elif Sq == 1:
            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False, scale=self.attn_scale)
        else:
            past = Sk - Sq
            mask = torch.ones((Sq, Sk), dtype=torch.bool)
            mask[:, past:] = torch.tril(torch.ones((Sq, Sq), dtype=torch.bool))
            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask, scale=self.attn_scale)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)
        attn_out = attn_out * torch.sigmoid(gate)
        return self._linear(f"model.layers.{layer_idx}.self_attn.o_proj.weight", attn_out, use_npu=use_npu)

    def _run_linear_attention(
        self,
        h_norm: torch.Tensor,
        layer_idx: int,
        visit_idx: int,
        cache: Optional[Qwen35VisitCache],
        use_npu: bool,
    ) -> torch.Tensor:
        B, S, _ = h_norm.shape
        mixed_qkv, z = self._linear_multi(
            [
                f"model.layers.{layer_idx}.linear_attn.in_proj_qkv.weight",
                f"model.layers.{layer_idx}.linear_attn.in_proj_z.weight",
            ],
            h_norm,
            use_npu=use_npu,
        )
        # Tiny FP32 scalar projections (N=16)
        a = F.linear(h_norm, self._lin_a_w[layer_idx])  # [B, S, Hv]
        b = F.linear(h_norm, self._lin_b_w[layer_idx])  # [B, S, Hv]

        conv_state = cache.conv_states.get(visit_idx) if cache is not None else None
        rec_state = cache.recurrent_states.get(visit_idx) if cache is not None else None

        # Depthwise causal Conv1d + SiLU with exact visit-indexed conv_state
        qkv_t = mixed_qkv.transpose(1, 2).contiguous()  # [B, C, S]
        ksize = self.conv_kernel_size
        if conv_state is not None and S == 1:
            # Fast exact single-token rolling dot product (clone avoids in-place alias overlap!)
            conv_state[:, :, :-1] = conv_state[:, :, 1:].clone()
            conv_state[:, :, -1] = qkv_t[:, :, 0]
            conv_out = F.silu((conv_state * self._lin_conv_w_2d[layer_idx]).sum(dim=-1, keepdim=True))
        else:
            if conv_state is not None:
                # Continuation chunk (S > 1 with prior state): prepend last ksize-1 inputs
                full_in = torch.cat([conv_state, qkv_t], dim=-1)
                if cache is not None:
                    conv_state.copy_(full_in[:, :, -ksize:])
                conv_in = full_in[:, :, -(S + ksize - 1) :]
                conv_out = F.conv1d(conv_in, self._lin_conv_w[layer_idx], padding=0, groups=qkv_t.shape[1])
                conv_out = F.silu(conv_out)
            else:
                if cache is not None:
                    if S < ksize:
                        padded = F.pad(qkv_t, (ksize - S, 0), value=0.0)
                    else:
                        padded = qkv_t[:, :, -ksize:]
                    cache.conv_states[visit_idx] = padded.clone()
                conv_out = F.conv1d(
                    qkv_t, self._lin_conv_w[layer_idx], padding=ksize - 1, groups=qkv_t.shape[1]
                )[:, :, :S]
                conv_out = F.silu(conv_out)

        qkv_act = conv_out.transpose(1, 2)  # [B, S, C]
        q_lin, k_lin, v_lin = torch.split(
            qkv_act, [self.linear_key_dim, self.linear_key_dim, self.linear_value_dim], dim=-1
        )
        q_lin = q_lin.view(B, S, self.linear_num_k_heads, self.linear_head_k_dim)
        k_lin = k_lin.view(B, S, self.linear_num_k_heads, self.linear_head_k_dim)
        v_lin = v_lin.view(B, S, self.linear_num_v_heads, self.linear_head_v_dim)

        beta = torch.sigmoid(b)
        g = self._lin_neg_exp_a[layer_idx] * F.softplus(a + self._lin_dt_bias[layer_idx])

        if S == 1 and rec_state is not None:
            core_out, new_state = _step_gated_delta_rule(q_lin, k_lin, v_lin, g, beta, rec_state)
        else:
            core_out, new_state = _chunk_gated_delta_rule(
                q_lin, k_lin, v_lin, g, beta, initial_state=rec_state, output_final_state=(cache is not None)
            )
            if cache is not None and new_state is not None:
                cache.recurrent_states[visit_idx] = new_state

        z_heads = z.view(B, S, self.linear_num_v_heads, self.linear_head_v_dim)
        normed = _rmsnorm_gated(core_out, self._lin_norm_w[layer_idx], z_heads, self.rms_norm_eps)
        normed = normed.reshape(B, S, self.linear_value_dim)
        return self._linear(f"model.layers.{layer_idx}.linear_attn.out_proj.weight", normed, use_npu=use_npu)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Optional[Qwen35VisitCache] = None,
        pos_offset: Optional[int] = None,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> torch.Tensor:
        run_npu = self.use_npu if use_npu is None else bool(use_npu)
        active_hooks = None if (self.fast_mode and hooks is None) else hooks

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        B, S = input_ids.shape

        if cache is not None:
            if cache.physical_order != self.physical_order:
                raise ValueError(
                    f"Cache schedule mismatch: cache has {cache.arm} ({len(cache.physical_order)}v), "
                    f"runner expects {self.arm} ({len(self.physical_order)}v)."
                )
            p_off = cache.seen_tokens if pos_offset is None else int(pos_offset)
        else:
            p_off = 0 if pos_offset is None else int(pos_offset)

        positions = torch.arange(p_off, p_off + S, dtype=torch.long).unsqueeze(0).expand(B, S)
        cos, sin = self._rope_cos_sin(positions)

        h = self.store.embed(input_ids).float()

        seen_phys: Dict[int, int] = {}
        for visit_idx, phys_idx in enumerate(self.physical_order):
            occ = seen_phys.get(phys_idx, 0)
            seen_phys[phys_idx] = occ + 1

            h_norm = _rmsnorm_zero_centered(h, self._layer_in_norm_w1[phys_idx], self.rms_norm_eps)
            if self.layer_types[phys_idx] == "full_attention":
                mixer_out = self._run_full_attention(h_norm, phys_idx, visit_idx, cos, sin, cache, run_npu)
            else:
                mixer_out = self._run_linear_attention(h_norm, phys_idx, visit_idx, cache, run_npu)
            h = h + mixer_out

            h_post = _rmsnorm_zero_centered(h, self._layer_post_norm_w1[phys_idx], self.rms_norm_eps)
            glu = self._swiglu(phys_idx, h_post, use_npu=run_npu)
            mlp_out = self._linear(f"model.layers.{phys_idx}.mlp.down_proj.weight", glu, use_npu=run_npu)
            h = h + mlp_out

            if active_hooks is not None:
                h = active_hooks.emit(SliceSite(self.arm, phys_idx, occ, "resid_post"), h.to(torch.bfloat16)).float()

        if cache is not None:
            cache.seen_tokens = p_off + S

        h = _rmsnorm_zero_centered(h, self._final_norm_w1, self.rms_norm_eps)
        if active_hooks is not None:
            h = active_hooks.emit(
                SliceSite("final", len(self.physical_order), 0, "final_norm"), h.to(torch.bfloat16)
            ).float()
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Optional[Qwen35VisitCache] = None,
        pos_offset: Optional[int] = None,
        logits_to_keep: int = 0,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> torch.Tensor:
        """Forward pass returning FP32 logits `[B, S_kept, vocab_size]`."""
        run_npu = self.use_npu if use_npu is None else bool(use_npu)
        h = self.forward_hidden(input_ids, cache=cache, pos_offset=pos_offset, use_npu=run_npu, hooks=hooks)
        if logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        return self.store.lm_head(h, use_npu=run_npu)

    def forward_next_token_greedy(
        self,
        input_ids: torch.Tensor,
        *,
        cache: Optional[Qwen35VisitCache] = None,
        pos_offset: Optional[int] = None,
        use_npu: Optional[bool] = None,
    ) -> int:
        """Zero-allocation streaming XDNA2 NPU lm_head argmax for maximum greedy decode speed."""
        run_npu = self.use_npu if use_npu is None else bool(use_npu)
        h = self.forward_hidden(input_ids, cache=cache, pos_offset=pos_offset, use_npu=run_npu)
        _, ids = self.store.lm_head_topk(h[:, -1:, :], top_k=1, use_npu=run_npu)
        return int(ids[0, 0, 0].item())

    def generate_greedy(
        self,
        input_ids: torch.Tensor | Sequence[int],
        *,
        max_new_tokens: int = 128,
        eos_token_ids: Optional[set[int]] = None,
        prefill_chunk: int = 512,
        return_stats: bool = False,
        on_token=None,
    ) -> Any:
        """Greedy autoregressive generation on AMD XDNA2 NPU with visit-indexed hybrid cache."""
        eos = eos_token_ids if eos_token_ids is not None else {248044, 248046}
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor([list(input_ids)], dtype=torch.long)
        elif input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

        prompt_len = int(input_ids.shape[1])
        cache = self.allocate_cache()
        st0 = self.backend.stats() if (self.use_npu and self.backend is not None) else None

        t0 = time.perf_counter()
        # Chunked prefill (512-tok aligned for XDNA2 RTM2)
        h_last = None
        for start in range(0, prompt_len, prefill_chunk):
            chunk = input_ids[:, start : start + prefill_chunk]
            h_last = self.forward_hidden(chunk, cache=cache, pos_offset=start)
        assert h_last is not None
        _, top_ids = self.store.lm_head_topk(h_last[:, -1:, :], top_k=1, use_npu=self.use_npu)
        next_tok = int(top_ids[0, 0, 0].item())
        prefill_s = time.perf_counter() - t0

        out_ids: List[int] = []
        t_dec0 = time.perf_counter()
        for step in range(max_new_tokens):
            if next_tok in eos:
                break
            out_ids.append(next_tok)
            if on_token is not None:
                on_token(step, next_tok)
            if step + 1 >= max_new_tokens:
                break
            tok_t = torch.tensor([[next_tok]], dtype=torch.long)
            next_tok = self.forward_next_token_greedy(tok_t, cache=cache)
        decode_s = time.perf_counter() - t_dec0

        if return_stats:
            npu_ops = 0
            if st0 is not None and self.backend is not None:
                st1 = self.backend.stats()
                npu_ops = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])
            return out_ids, Qwen35GimmeGenStats(
                arm=self.arm,
                num_visits=len(self.physical_order),
                prompt_tokens=prompt_len,
                generated_tokens=len(out_ids),
                prefill_s=prefill_s,
                decode_s=decode_s,
                npu_dispatches=npu_ops,
            )
        return out_ids

    def close(self) -> None:
        self.store.close()
