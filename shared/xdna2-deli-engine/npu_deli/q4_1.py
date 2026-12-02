"""Q4_1 packing & dequantization for AMD XDNA2 AIE2P NPU kernels (lm_head.xclbin & dequant.xclbin)."""
from __future__ import annotations

from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F


def pack_q4_1_nx(
    w: torch.Tensor,
    row_block_size: int = 32,
    col_block_size: int = 256,
    parallel_size: int = 16,
    row_chunk: int = 2048,
) -> Tuple[np.ndarray, float]:
    """Quantize FP32/BF16 (N, K) -> FLM Q4_1 NPU2 blocks [N/32, K/256, 5120] uint8.

    Matches FastFlowLM Q4_1 layout:
      - Per-32-element group affine quant: q = round((w - m) / d) in [0..15]
      - 5120 bytes per (32, 256) tile = 512B bf16 d + 512B bf16 m + 4096B packed nibbles.
    """
    assert w.ndim == 2
    rows, cols = w.shape
    assert rows % row_block_size == 0, f"rows={rows} not mult of {row_block_size}"
    assert cols % col_block_size == 0, f"cols={cols} not mult of {col_block_size}"

    p_blocks = rows // row_block_size
    u_blocks = cols // col_block_size
    g_per_col_blk = col_block_size // 32
    r_div_par = row_block_size // parallel_size
    chunk_bytes = 5120

    out = np.empty((p_blocks, u_blocks, chunk_bytes), dtype=np.uint8)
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
        inv_d = torch.where(
            d_bf > 0,
            1.0 / torch.where(d_bf > 0, d_bf, torch.ones_like(d_bf)),
            torch.zeros_like(d_bf),
        )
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
            .view(torch.uint8)
            .numpy()
        )
        m_blk = (
            m_bf.reshape(np_p, row_block_size, u_blocks, g_per_col_blk)
            .permute(0, 2, 3, 1)
            .contiguous()
            .reshape(np_p, u_blocks, -1)
            .to(torch.bfloat16)
            .view(torch.uint8)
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
            .numpy()
        )
        out[p0:p1] = np.concatenate([d_blk, m_blk, q_packed], axis=-1)

    rel_l2 = (sq_err ** 0.5) / max(sq_ref ** 0.5, 1e-12)
    return out, rel_l2


def dequant_q4_1_nx(blocks: np.ndarray) -> torch.Tensor:
    """Exact CPU reference dequantization of [N/32, K/256, 5120] uint8 -> FP32 [N, K]."""
    p_blocks, u_blocks, chunk_bytes = blocks.shape
    assert chunk_bytes == 5120
    row_block_size, col_block_size, parallel_size = 32, 256, 16
    g_per_col_blk = col_block_size // 32
    r_div_par = row_block_size // parallel_size

    d_raw = torch.from_numpy(np.ascontiguousarray(blocks[..., :512])).view(torch.bfloat16).to(torch.float32)
    m_raw = torch.from_numpy(np.ascontiguousarray(blocks[..., 512:1024])).view(torch.bfloat16).to(torch.float32)
    q_raw = torch.from_numpy(np.ascontiguousarray(blocks[..., 1024:]))

    d = d_raw.reshape(p_blocks, u_blocks, g_per_col_blk, row_block_size).permute(0, 3, 1, 2).reshape(
        p_blocks * row_block_size, u_blocks * g_per_col_blk, 1
    )
    m = m_raw.reshape(p_blocks, u_blocks, g_per_col_blk, row_block_size).permute(0, 3, 1, 2).reshape(
        p_blocks * row_block_size, u_blocks * g_per_col_blk, 1
    )

    # q_raw: [p, u, r_div_par, 256, 8] -> unpack 2 nibbles -> [p, u, r_div_par, 256, 8, 2]
    q_packed = q_raw.reshape(p_blocks, u_blocks, r_div_par, col_block_size, parallel_size // 2)
    q_lo = (q_packed & 0x0F).to(torch.float32)
    q_hi = ((q_packed >> 4) & 0x0F).to(torch.float32)
    q = torch.stack([q_lo, q_hi], dim=-1)  # [p, u, r_div_par, 256, 8, 2]
    q = q.permute(0, 1, 2, 4, 5, 3).reshape(p_blocks, u_blocks, row_block_size, col_block_size)
    q = q.permute(0, 2, 1, 3).reshape(p_blocks * row_block_size, u_blocks * g_per_col_blk, 32)
    return (q * d + m).reshape(p_blocks * row_block_size, u_blocks * col_block_size)


def reorder_q4_1_for_dequant(blocks: np.ndarray, vertical_blocks: int = 2, interleave_bytes: int = 0) -> np.ndarray:
    """Reorder [N/32, K/256, 5120] uint8 for dequant.xclbin (matches Dequant::Impl::reorder_cpy)."""
    p_blocks, u_blocks, chunk_bytes = blocks.shape
    assert p_blocks % vertical_blocks == 0
    # [p//vb, vb, u, 5120] -> [p//vb, u, vb, 5120]
    reordered = blocks.reshape(p_blocks // vertical_blocks, vertical_blocks, u_blocks, chunk_bytes)
    reordered = reordered.transpose(0, 2, 1, 3)
    if interleave_bytes > 0:
        assert chunk_bytes % interleave_bytes == 0
        n_stripes = chunk_bytes // interleave_bytes
        # [p//vb, u, vb, n_stripes, ib] -> [p//vb, u, n_stripes, vb, ib]
        reordered = reordered.reshape(
            p_blocks // vertical_blocks, u_blocks, vertical_blocks, n_stripes, interleave_bytes
        ).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(reordered.reshape(-1))
