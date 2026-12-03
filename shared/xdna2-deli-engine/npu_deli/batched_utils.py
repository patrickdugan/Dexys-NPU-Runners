"""Shared helpers for high-throughput batched AMD XDNA2 NPU rollouts (B = 1..512)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


def sample_from_topk(
    vals: torch.Tensor,  # [B, K] FP32 descending logits
    ids: torch.Tensor,   # [B, K] int32 token IDs
    temperature: float = 0.0,
    top_p: float = 0.95,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Fast vectorized greedy or temperature + top-p sampling from C++ streaming top-k outputs -> LongTensor [B]."""
    if temperature <= 0.0 or vals.shape[1] == 1:
        return ids[:, 0].to(torch.long)
    scaled = vals / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        mask = (cdf - probs) > top_p
        probs = probs.masked_fill(mask, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    pick = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    return ids.gather(1, pick.unsqueeze(1)).squeeze(1).to(torch.long)


def ensure_kv_capacity(
    kv_cache: Dict[Tuple[int, int], list],
    key_id: Tuple[int, int],
    B: int,
    Hkv: int,
    D: int,
    need_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ensure pre-allocated contiguous [B, Hkv, cap, D] FP32 KV cache has room for need_len positions."""
    entry = kv_cache.get(key_id)
    if entry is None:
        cap = max(64, ((need_len + 63) // 64) * 64)
        kb = torch.zeros((B, Hkv, cap, D), dtype=torch.float32)
        vb = torch.zeros((B, Hkv, cap, D), dtype=torch.float32)
        kv_cache[key_id] = [kb, vb, 0]
        return kb, vb
    kb, vb, prev_len = entry
    if need_len > kb.shape[2]:
        new_cap = max(((need_len + 63) // 64) * 64, kb.shape[2] * 2)
        kb_new = torch.zeros((B, Hkv, new_cap, D), dtype=torch.float32)
        vb_new = torch.zeros((B, Hkv, new_cap, D), dtype=torch.float32)
        copy_n = min(prev_len, kb.shape[2])
        if copy_n > 0:
            kb_new[:, :, :copy_n, :] = kb[:, :, :copy_n, :]
            vb_new[:, :, :copy_n, :] = vb[:, :, :copy_n, :]
        entry[0], entry[1] = kb_new, vb_new
        return kb_new, vb_new
    return kb, vb


def expand_prefix_kv_cache(
    kv_cache_b1: Dict[Tuple[int, int], list],
    B: int,
    max_new_tokens: int,
) -> Dict[Tuple[int, int], list]:
    """Broadcast a single B=1 prefilled KV cache into a contiguous [B, Hkv, cap, D] cache for B parallel rollouts."""
    expanded: Dict[Tuple[int, int], list] = {}
    for key_id, (kb1, vb1, cur_len) in kv_cache_b1.items():
        _, Hkv, _, D = kb1.shape
        cap = max(64, ((cur_len + max_new_tokens + 16 + 63) // 64) * 64)
        kb = torch.empty((B, Hkv, cap, D), dtype=torch.float32)
        vb = torch.empty((B, Hkv, cap, D), dtype=torch.float32)
        kb[:, :, :cur_len, :] = kb1[:, :, :cur_len, :].expand(B, Hkv, cur_len, D)
        vb[:, :, :cur_len, :] = vb1[:, :, :cur_len, :].expand(B, Hkv, cur_len, D)
        expanded[key_id] = [kb, vb, cur_len]
    return expanded


def left_pad_prompts(
    prompts_ids: List[List[int]],
    pad_token_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad variable-length token ID lists -> (input_ids [B, S_max], start_pos [B] i32, seq_lens [B] i32)."""
    B = len(prompts_ids)
    assert B > 0
    max_len = max(len(p) for p in prompts_ids)
    input_ids = torch.full((B, max_len), int(pad_token_id), dtype=torch.long)
    start_pos = torch.empty((B,), dtype=torch.int32)
    seq_lens = torch.empty((B,), dtype=torch.int32)
    for i, p in enumerate(prompts_ids):
        n = len(p)
        pad = max_len - n
        if n > 0:
            input_ids[i, pad:] = torch.tensor(p, dtype=torch.long)
        start_pos[i] = pad
        seq_lens[i] = n
    return input_ids, start_pos, seq_lens
