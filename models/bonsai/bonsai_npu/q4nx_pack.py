"""Exact vectorized FLM NPU2 (XDNA2 / AIE2P) Q4NX weight packers.

Implements byte-exact layouts expected by FastFlowLM v1.0.14 AIE2P NPU kernels:
  - Q4_K (`q4k_block_t`, 4736 B per 32x256 chunk, 4.625 bpw):
      Used by Qwen3.5 (2B, 4B, 9B) and Qwen3.8-27B (+ MTP) linear layers.
  - Q8_0 (`q8nx`, 8704 B per 32x256 chunk, 8.5 bpw):
      Used by Qwen3.5 / Qwen3.8 lm_head, embed_tokens (27B), ssm_alpha/beta.
  - Q4_1 (`q41_block_t`, 5120 B per 32x256 chunk, 5.0 bpw, parallel_size=16):
      Used by Qwen3-8B (Bonsai-8B) linear layers and lm_head.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _to_bf16_up_torch(x: torch.Tensor) -> torch.Tensor:
    """Round magnitude of non-negative float32 UP to a BF16-representable float32."""
    u = x.contiguous().view(torch.int32)
    r = torch.where((u & 0xFFFF) != 0, 0x10000, 0).to(torch.int32)
    return ((u + r) & -0x10000).view(torch.float32)


def _bf16_next_up_torch(x: torch.Tensor, n: int) -> torch.Tensor:
    if n == 0:
        return x
    u = x.contiguous().view(torch.int32)
    return (u + (n * 0x10000)).view(torch.float32)


def _refit_one_side_torch(
    t: torch.Tensor, search: int = 3, cap: float = 255.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multi-threaded PyTorch port of FastFlowLM's Q4_K (BF16 P', uint8 p'_j) refit.

    Input `t` has shape (N_superblocks, 8), non-negative float32 (or same-sign per super-block).
    Returns (P_bf16_f32 [N_sb], p_u8_f32 [N_sb, 8]).
    """
    t = t.to(torch.float32).contiguous()
    abs_t = t.abs()
    tmax, idx = abs_t.max(dim=-1)
    lead = t.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    sigma = torch.where(lead < 0, -1.0, 1.0)
    t = sigma.unsqueeze(-1) * t
    live = tmax > 0
    base = _to_bf16_up_torch(tmax / cap)

    best_P = torch.zeros_like(base)
    best_p = torch.zeros_like(t)
    best_e = torch.full_like(base, float("inf"))

    for c in range(search + 1):
        Pc = torch.where(live, _bf16_next_up_torch(base, c), torch.zeros_like(base))
        safe_Pc = torch.where(live, Pc, torch.ones_like(Pc))
        inv = torch.where(live, 1.0 / safe_Pc, torch.zeros_like(Pc))
        pc = torch.clamp(torch.round(t * inv.unsqueeze(-1)), 0.0, cap)
        diff = Pc.unsqueeze(-1) * pc - t
        err = (diff * diff).sum(dim=-1)
        take = err < best_e
        best_e = torch.where(take, err, best_e)
        best_P = torch.where(take, Pc, best_P)
        best_p = torch.where(take.unsqueeze(-1), pc, best_p)

    return sigma * best_P, best_p


def quantize_group32_asymmetric_q4(
    w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast vectorized 32-element asymmetric uint4 quantization: w ~= t * q - u (t>=0, u>=0).

    Uses range initialization + 1-step exact least-squares refinement of (t, u).
    """
    assert w.ndim == 2
    rows, cols = w.shape
    assert cols % 32 == 0, f"cols={cols} must be divisible by 32"
    n_groups = cols // 32

    wg = w.to(torch.float32).reshape(rows, n_groups, 32)
    w_min = wg.amin(dim=-1)
    w_max = wg.amax(dim=-1)

    lo = torch.clamp(w_min, max=0.0)
    hi = torch.clamp(w_max, min=0.0)
    t = (hi - lo) / 15.0
    u = -lo

    inv_t = torch.where(t > 0, 1.0 / torch.where(t > 0, t, torch.ones_like(t)), torch.zeros_like(t))
    q = torch.clamp(torch.round((wg + u.unsqueeze(-1)) * inv_t.unsqueeze(-1)), 0.0, 15.0)

    # 1-step least-squares refinement of (t, u) keeping t >= 0, u >= 0
    sq = q.sum(dim=-1)
    sq2 = (q * q).sum(dim=-1)
    sw = wg.sum(dim=-1)
    sqw = (q * wg).sum(dim=-1)
    denom = 32.0 * sq2 - sq * sq
    valid = denom > 1e-6
    t_ls = torch.where(valid, (32.0 * sqw - sq * sw) / torch.where(valid, denom, torch.ones_like(denom)), t)
    u_ls = torch.where(valid, (sq * t_ls - sw) / 32.0, u)
    accept = valid & (t_ls >= 0.0) & (u_ls >= 0.0)
    t = torch.where(accept, t_ls, t)
    u = torch.where(accept, u_ls, u)

    inv_t = torch.where(t > 0, 1.0 / torch.where(t > 0, t, torch.ones_like(t)), torch.zeros_like(t))
    q = torch.clamp(torch.round((wg + u.unsqueeze(-1)) * inv_t.unsqueeze(-1)), 0.0, 15.0)

    return t.contiguous(), u.contiguous(), q.reshape(rows, cols).contiguous()


def pack_q4k_from_fp32(
    w: torch.Tensor,
    row_block_size: int = 32,
    col_block_size: int = 256,
    keep_block_in_2d: bool = True,
    search: int = 3,
    row_chunk: int = 2048,
) -> Tuple[torch.Tensor, float]:
    """Quantize FP32 (R, C) -> exact FLM Q4_K NPU2 tensor [R/32, C/256, 4736] int8.

    Returns (packed_int8_tensor, relative_l2_error).
    """
    assert w.ndim == 2
    rows, cols = w.shape
    assert rows % row_block_size == 0, f"rows={rows} not divisible by {row_block_size}"
    assert cols % 256 == 0, f"cols={cols} not divisible by 256"

    if cols % col_block_size != 0:
        cols_pad = ((cols + col_block_size - 1) // col_block_size) * col_block_size
        w = F.pad(w, (0, cols_pad - cols), "constant", 0.0)
        cols = cols_pad

    p_blocks = rows // row_block_size
    u_blocks = cols // col_block_size
    chunk_bytes = 4736

    out = np.empty((p_blocks, u_blocks, chunk_bytes), dtype=np.int8)
    sq_err = 0.0
    sq_ref = 0.0

    rc = max(row_block_size, (row_chunk // row_block_size) * row_block_size)
    g_per_col_blk = col_block_size // 32   # 8
    sb_per_col_blk = col_block_size // 256 # 1

    for r0 in range(0, rows, rc):
        r1 = min(r0 + rc, rows)
        p0 = r0 // row_block_size
        p1 = r1 // row_block_size
        np_p = p1 - p0
        n_r = r1 - r0
        w_sub = w[r0:r1].to(torch.float32)

        t, u_val, q = quantize_group32_asymmetric_q4(w_sub)

        # Multi-threaded PyTorch refit per 256-col super-block (8 groups of 32)
        S_t, s8_t = _refit_one_side_torch(t.reshape(-1, 8), search=search)
        M_t, m8_t = _refit_one_side_torch(u_val.reshape(-1, 8), search=search)

        S_t = S_t.reshape(n_r, cols // 256)
        M_t = M_t.reshape(n_r, cols // 256)
        s8_t = s8_t.reshape(n_r, cols // 32)
        m8_t = m8_t.reshape(n_r, cols // 32)

        # Track actual post-BF16-refit reconstruction error
        S_bf = S_t.to(torch.bfloat16).to(torch.float32)
        M_bf = M_t.to(torch.bfloat16).to(torch.float32)
        eff_t = (S_bf.unsqueeze(-1) * s8_t.reshape(n_r, cols // 256, 8)).reshape(n_r, cols // 32)
        eff_u = (M_bf.unsqueeze(-1) * m8_t.reshape(n_r, cols // 256, 8)).reshape(n_r, cols // 32)
        w_hat = (eff_t.unsqueeze(-1) * q.reshape(n_r, cols // 32, 32) - eff_u.unsqueeze(-1)).reshape(n_r, cols)
        diff = w_sub - w_hat
        sq_err += float((diff * diff).sum().item())
        sq_ref += float((w_sub * w_sub).sum().item())

        s8_blk = (
            s8_t.reshape(np_p, row_block_size, u_blocks, g_per_col_blk)
            .permute(0, 2, 3, 1)
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .to(torch.uint8)
            .view(torch.int8)
            .numpy()
        )
        m8_blk = (
            m8_t.reshape(np_p, row_block_size, u_blocks, g_per_col_blk)
            .permute(0, 2, 3, 1)
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .to(torch.uint8)
            .view(torch.int8)
            .numpy()
        )
        S_blk = (
            S_t.reshape(np_p, row_block_size, u_blocks, sb_per_col_blk)
            .permute(0, 2, 3, 1)
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .to(torch.bfloat16)
            .view(torch.int8)
            .numpy()
        )
        M_blk = (
            (-M_t)  # kernel adds the min path!
            .reshape(np_p, row_block_size, u_blocks, sb_per_col_blk)
            .permute(0, 2, 3, 1)
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .to(torch.bfloat16)
            .view(torch.int8)
            .numpy()
        )
        q_u8 = (
            q.reshape(np_p, row_block_size, u_blocks, col_block_size)
            .permute(0, 2, 1, 3)
            .reshape(np_p, u_blocks, row_block_size // 2, 2, col_block_size)
            .permute(0, 1, 4, 2, 3)
            .to(torch.uint8)
        )
        q_packed = (
            ((q_u8[..., 0] & 0x0F) | ((q_u8[..., 1] & 0x0F) << 4))
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .view(torch.int8)
            .numpy()
        )

        out[p0:p1] = np.concatenate([s8_blk, m8_blk, q_packed, S_blk, M_blk], axis=-1)

    res = torch.from_numpy(out)
    if not keep_block_in_2d:
        res = res.reshape(-1, chunk_bytes)
    rel_l2 = (sq_err ** 0.5) / max(sq_ref ** 0.5, 1e-12)
    return res, rel_l2


def pack_q8nx_from_fp32(
    w: torch.Tensor,
    row_block_size: int = 32,
    col_block_size: int = 256,
    parallel_size: int = 32,
    keep_block_in_2d: bool = True,
    row_chunk: int = 4096,
) -> Tuple[torch.Tensor, float]:
    """Quantize FP32 (R, C) -> exact FLM Q8_0 NPU2 tensor [R/32, C/256, 8704] int8."""
    assert w.ndim == 2
    rows, cols = w.shape
    assert rows % row_block_size == 0, f"rows={rows} not divisible by {row_block_size}"
    assert cols % 32 == 0, f"cols={cols} not divisible by 32"
    assert row_block_size % parallel_size == 0

    if cols % col_block_size != 0:
        cols_pad = ((cols + col_block_size - 1) // col_block_size) * col_block_size
        w = F.pad(w, (0, cols_pad - cols), "constant", 0.0)
        cols = cols_pad

    p_blocks = rows // row_block_size
    u_blocks = cols // col_block_size
    g_per_col_blk = col_block_size // 32
    chunk_bytes = 8704

    out = np.empty((p_blocks, u_blocks, chunk_bytes), dtype=np.int8)
    sq_err = 0.0
    sq_ref = 0.0

    rc = max(row_block_size, (row_chunk // row_block_size) * row_block_size)
    r_div_par = row_block_size // parallel_size

    for r0 in range(0, rows, rc):
        r1 = min(r0 + rc, rows)
        p0 = r0 // row_block_size
        p1 = r1 // row_block_size
        np_p = p1 - p0
        n_r = r1 - r0

        w_sub = w[r0:r1].to(torch.float32)
        wg = w_sub.reshape(n_r, cols // 32, 32)
        amax = wg.abs().amax(dim=-1)
        d_bf = (amax / 127.0).to(torch.bfloat16).to(torch.float32)
        inv_d = torch.where(d_bf > 0, 1.0 / torch.where(d_bf > 0, d_bf, torch.ones_like(d_bf)), torch.zeros_like(d_bf))
        q = torch.clamp(torch.round(wg * inv_d.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)

        w_hat = (q.to(torch.float32) * d_bf.unsqueeze(-1)).reshape(n_r, cols)
        diff = w_sub - w_hat
        sq_err += float((diff * diff).sum().item())
        sq_ref += float((w_sub * w_sub).sum().item())

        s_blk = (
            d_bf.reshape(np_p, row_block_size, u_blocks, g_per_col_blk)
            .permute(0, 2, 3, 1)
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .to(torch.bfloat16)
            .view(torch.int8)
            .numpy()
        )
        q_blk = (
            q.reshape(np_p, row_block_size, u_blocks, col_block_size)
            .permute(0, 2, 1, 3)
            .reshape(np_p, u_blocks, r_div_par, parallel_size, col_block_size)
            .permute(0, 1, 2, 4, 3)
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .numpy()
        )

        out[p0:p1] = np.concatenate([s_blk, q_blk], axis=-1)

    res = torch.from_numpy(out)
    if not keep_block_in_2d:
        res = res.reshape(-1, chunk_bytes)
    rel_l2 = (sq_err ** 0.5) / max(sq_ref ** 0.5, 1e-12)
    return res, rel_l2


def pack_q4_1_nx_from_fp32(
    w: torch.Tensor,
    row_block_size: int = 32,
    col_block_size: int = 256,
    parallel_size: int = 16,
    keep_block_in_2d: bool = False,
    row_chunk: int = 2048,
) -> Tuple[torch.Tensor, float]:
    """Quantize FP32 (R, C) -> exact FLM Q4_1 NPU2 tensor [(R/32)*(C/256), 5120] int8."""
    assert w.ndim == 2
    rows, cols = w.shape
    assert rows % row_block_size == 0
    assert cols % 32 == 0
    assert row_block_size % parallel_size == 0

    if cols % col_block_size != 0:
        cols_pad = ((cols + col_block_size - 1) // col_block_size) * col_block_size
        w = F.pad(w, (0, cols_pad - cols), "constant", 0.0)
        cols = cols_pad

    p_blocks = rows // row_block_size
    u_blocks = cols // col_block_size
    g_per_col_blk = col_block_size // 32
    r_div_par = row_block_size // parallel_size
    chunk_bytes = 5120

    out = np.empty((p_blocks, u_blocks, chunk_bytes), dtype=np.int8)
    sq_err = 0.0
    sq_ref = 0.0

    rc = max(row_block_size, (row_chunk // row_block_size) * row_block_size)
    for r0 in range(0, rows, rc):
        r1 = min(r0 + rc, rows)
        p0 = r0 // row_block_size
        p1 = r1 // row_block_size
        np_p = p1 - p0
        n_r = r1 - r0

        w_sub = w[r0:r1].to(torch.float32)
        wg = w_sub.reshape(n_r, cols // 32, 32)
        w_min = wg.amin(dim=-1)
        w_max = wg.amax(dim=-1)
        d_bf = ((w_max - w_min) / 15.0).to(torch.bfloat16).to(torch.float32)
        m_bf = w_min.to(torch.bfloat16).to(torch.float32)
        inv_d = torch.where(d_bf > 0, 1.0 / torch.where(d_bf > 0, d_bf, torch.ones_like(d_bf)), torch.zeros_like(d_bf))
        q = torch.clamp(torch.round((wg - m_bf.unsqueeze(-1)) * inv_d.unsqueeze(-1)), 0.0, 15.0)

        w_hat = (q * d_bf.unsqueeze(-1) + m_bf.unsqueeze(-1)).reshape(n_r, cols)
        diff = w_sub - w_hat
        sq_err += float((diff * diff).sum().item())
        sq_ref += float((w_sub * w_sub).sum().item())

        d_blk = (
            d_bf.reshape(np_p, row_block_size, u_blocks, g_per_col_blk)
            .permute(0, 2, 3, 1)
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .to(torch.bfloat16)
            .view(torch.int8)
            .numpy()
        )
        m_blk = (
            m_bf.reshape(np_p, row_block_size, u_blocks, g_per_col_blk)
            .permute(0, 2, 3, 1)
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .to(torch.bfloat16)
            .view(torch.int8)
            .numpy()
        )
        q_u8 = (
            q.reshape(np_p, row_block_size, u_blocks, col_block_size)
            .permute(0, 2, 1, 3)
            .reshape(np_p, u_blocks, r_div_par, parallel_size // 2, 2, col_block_size)
            .permute(0, 1, 2, 5, 3, 4)
            .to(torch.uint8)
        )
        q_packed = (
            ((q_u8[..., 0] & 0x0F) | ((q_u8[..., 1] & 0x0F) << 4))
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .view(torch.int8)
            .numpy()
        )
        out[p0:p1] = np.concatenate([d_blk, m_blk, q_packed], axis=-1)

    res = torch.from_numpy(out)
    if not keep_block_in_2d:
        res = res.reshape(-1, chunk_bytes)
    rel_l2 = (sq_err ** 0.5) / max(sq_ref ** 0.5, 1e-12)
    return res, rel_l2
