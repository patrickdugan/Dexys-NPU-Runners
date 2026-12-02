"""AMD XDNA2 NPU Weight Store for Inkling-2-Mini (Resident Dense BOs + LRU MoE Expert BO Cache).

Streams directly from a memory-mapped Inkling-2-Mini GGUF (Q8_0 dense + NVFP4/Q5_K/Q8_0 MoE experts),
pads K to multiples of 512 and N to multiples of 128 for AIE2P `dequant.xclbin + mm.xclbin`,
repacks to Q4_1 NX tiled layout on demand, and manages a bounded LRU XRT BO cache for the 128x24
MoE experts so total host RAM stays compact and discrete GPU VRAM stays at 0 MiB.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from npu_deli.q4_1 import pack_q4_1_nx, reorder_q4_1_for_dequant
from npu_deli.xdna2_backend import Xdna2DeliBackend, Xdna2U8Buffer

from gguf_inkling import InklingGGUF


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


@dataclass
class _NpuMatrixEntry:
    bo: Xdna2U8Buffer
    N: int
    K: int
    N_pad: int
    K_pad: int


class InklingNpuWeightStore:
    """Deli-sliced NPU weight store for Inkling-2-Mini backed by zero-copy GGUF mmap."""

    def __init__(
        self,
        gguf_path: Path,
        backend: Optional[Xdna2DeliBackend] = None,
        use_npu: bool = True,
        max_cached_experts: int = 512,
        cache_lm_head_npu: bool = False,
        load_vocab: bool = False,
        disk_cache_dir: Optional[Path] = None,
    ) -> None:
        self.gguf = InklingGGUF(gguf_path, load_vocab=load_vocab)
        self.backend = backend
        self.use_npu = use_npu and (backend is not None)
        self.max_cached_experts = max_cached_experts
        self.cache_lm_head_npu = cache_lm_head_npu
        self.disk_cache_dir = Path(disk_cache_dir) if disk_cache_dir is not None else None
        if self.disk_cache_dir is not None:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)

        # Cached small F32/BF16 tensors (norms, convs, loop controllers, router, clip, rel_bias)
        self._small_fp32: Dict[str, torch.Tensor] = {}

        # Resident NPU BOs for dense attention projections (24 layers x 6 mats ≈ ~550 MB)
        self._dense_bos: Dict[str, _NpuMatrixEntry] = {}

        # Bounded LRU NPU BO cache for MoE expert slices: key=(tensor_name, expert_idx)
        self._expert_bos: "OrderedDict[Tuple[str, int], _NpuMatrixEntry]" = OrderedDict()
        self.expert_cache_hits = 0
        self.expert_cache_misses = 0

        # Optional cached CPU FP32 dense matrices when running reference mode
        self._cpu_dense: Dict[str, torch.Tensor] = {}

        # Optional chunked NPU BOs for lm_head (output.weight)
        self._lm_head_bos: list[Tuple[int, int, _NpuMatrixEntry]] = []

    def get_small_fp32(self, name: str) -> torch.Tensor:
        t = self._small_fp32.get(name)
        if t is None:
            t = self.gguf.read_tensor_fp32(name)
            self._small_fp32[name] = t
        return t

    def has_tensor(self, name: str) -> bool:
        return self.gguf.has_tensor(name)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Exact Q8_0 embedding lookup -> FP32 [B, S, H]."""
        orig = token_ids.shape
        flat_ids = token_ids.detach().cpu().reshape(-1).tolist()
        rows = self.gguf.read_rows_fp32("token_embd.weight", flat_ids)
        return rows.reshape(*orig, -1)

    def _pack_to_npu_entry(self, w_fp32: torch.Tensor, cache_key: Optional[str] = None) -> _NpuMatrixEntry:
        """Pad [N, K] -> [N_pad, K_pad], quantize Q4_1, reorder for dequant.xclbin, upload to XRT BO."""
        assert self.backend is not None
        N, K = w_fp32.shape
        N_pad = _align_up(N, 128)
        K_pad = _align_up(K, 512)
        cache_file = (self.disk_cache_dir / f"{cache_key}.q41") if (self.disk_cache_dir and cache_key) else None
        if cache_file is not None and cache_file.exists():
            reordered = np.fromfile(cache_file, dtype=np.uint8)
        else:
            if N_pad != N or K_pad != K:
                w_pad = F.pad(w_fp32, (0, K_pad - K, 0, N_pad - N))
            else:
                w_pad = w_fp32
            blocks, _ = pack_q4_1_nx(w_pad)
            reordered = reorder_q4_1_for_dequant(blocks)
            if cache_file is not None:
                reordered.tofile(cache_file)
        bo = self.backend.alloc_u8(reordered.size)
        bo.copy_from(reordered)
        return _NpuMatrixEntry(bo=bo, N=N, K=K, N_pad=N_pad, K_pad=K_pad)

    def _get_or_load_dense_entry(self, name: str) -> _NpuMatrixEntry:
        entry = self._dense_bos.get(name)
        if entry is None:
            w = self.gguf.read_tensor_fp32(name)
            entry = self._pack_to_npu_entry(w, cache_key=name.replace(".", "_"))
            self._dense_bos[name] = entry
        return entry

    def linear_dense_multi(self, x: torch.Tensor, names: List[str], use_npu: Optional[bool] = None) -> List[torch.Tensor]:
        """Fused C++ multi-projection dispatch for dense projections sharing input X (syncs X ONCE)."""
        npu = self.use_npu if use_npu is None else use_npu
        if npu and self.backend is not None:
            entries = [self._get_or_load_dense_entry(n) for n in names]
            K = entries[0].K
            K_pad = entries[0].K_pad
            orig_shape = x.shape
            x2d = x.reshape(-1, K).to(torch.bfloat16)
            if K_pad != K:
                x2d = F.pad(x2d, (0, K_pad - K))
            projs = [(e.bo, e.N_pad, 0) for e in entries]
            outs = self.backend.linear_multi_fast(x2d, projs, K_pad)
            return [
                (y[:, : e.N] if e.N_pad != e.N else y).reshape(*orig_shape[:-1], e.N).float()
                for y, e in zip(outs, entries)
            ]
        return [self.linear_dense(x, n, use_npu=False) for n in names]

    def _dispatch_npu(self, x: torch.Tensor, entry: _NpuMatrixEntry, act_mode: int = 0) -> torch.Tensor:
        assert self.backend is not None
        orig_shape = x.shape
        K = orig_shape[-1]
        assert K == entry.K, f"Input K={K} != weight K={entry.K}"
        x2d = x.reshape(-1, K).to(torch.bfloat16)
        if entry.K_pad != K:
            x2d = F.pad(x2d, (0, entry.K_pad - K))
        y2d = self.backend.linear_batched_q4_1(x2d, entry.bo, entry.K_pad, entry.N_pad, act_mode=act_mode)
        if entry.N_pad != entry.N:
            y2d = y2d[:, : entry.N]
        return y2d.reshape(*orig_shape[:-1], entry.N).float()

    def linear_dense(self, x: torch.Tensor, name: str, use_npu: Optional[bool] = None) -> torch.Tensor:
        """Execute a 2D dense projection Y = X @ W^T on AMD XDNA2 NPU (or exact FP32 CPU ref)."""
        npu = self.use_npu if use_npu is None else use_npu
        if npu and self.backend is not None:
            entry = self._get_or_load_dense_entry(name)
            return self._dispatch_npu(x, entry)

        w = self._cpu_dense.get(name)
        if w is None:
            w = self.gguf.read_tensor_fp32(name)
            if w.numel() <= 16_000_000:
                self._cpu_dense[name] = w
        return F.linear(x.float(), w)

    def linear_expert(
        self,
        x: torch.Tensor,
        name: str,
        expert_idx: int,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        """Execute a single MoE expert projection Y = X @ W[expert_idx]^T on XDNA2 NPU or CPU ref."""
        npu = self.use_npu if use_npu is None else use_npu
        if npu and self.backend is not None:
            key = (name, int(expert_idx))
            entry = self._expert_bos.get(key)
            if entry is not None:
                self.expert_cache_hits += 1
                self._expert_bos.move_to_end(key)
            else:
                self.expert_cache_misses += 1
                if len(self._expert_bos) >= self.max_cached_experts:
                    _, old = self._expert_bos.popitem(last=False)
                    old.bo.close()
                w = self.gguf.read_expert_fp32(name, expert_idx)
                ck = f"{name.replace('.', '_')}_e{expert_idx}"
                entry = self._pack_to_npu_entry(w, cache_key=ck)
                self._expert_bos[key] = entry
            return self._dispatch_npu(x, entry)

        w = self.gguf.read_expert_fp32(name, expert_idx)
        return F.linear(x.float(), w)

    def lm_head(self, x: torch.Tensor, vocab_unpadded: int, use_npu: Optional[bool] = None) -> torch.Tensor:
        """Compute unpadded vocabulary logits [..., vocab_unpadded] in chunks (NPU or CPU)."""
        npu = self.use_npu if use_npu is None else use_npu
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K).float()
        M = x2d.shape[0]
        meta = self.gguf.tensors["output.weight"]
        N_total = meta.dims_gguf[1]  # 201024
        chunk_rows = 8192

        out = torch.empty((M, vocab_unpadded), dtype=torch.float32)

        if npu and self.backend is not None and self.cache_lm_head_npu:
            if not self._lm_head_bos:
                for r0 in range(0, vocab_unpadded, chunk_rows):
                    nr = min(chunk_rows, N_total - r0)
                    w = self.gguf.read_row_chunk_fp32("output.weight", r0, nr)
                    entry = self._pack_to_npu_entry(w)
                    self._lm_head_bos.append((r0, min(nr, vocab_unpadded - r0), entry))
            for r0, valid_nr, entry in self._lm_head_bos:
                y = self._dispatch_npu(x2d, entry)
                out[:, r0 : r0 + valid_nr] = y[:, :valid_nr]
            return out.reshape(*orig_shape[:-1], vocab_unpadded)

        # Uncached one-off lm_head uses fast streaming Q8_0 CPU matvec (0.4s vs 60s throwaway Q4_1 pack);
        # pass cache_lm_head_npu=True to keep lm_head resident in XDNA2 Q4_1 BOs for multi-token decode.
        for r0 in range(0, vocab_unpadded, chunk_rows):
            nr = min(chunk_rows, vocab_unpadded - r0)
            w = self.gguf.read_row_chunk_fp32("output.weight", r0, nr)
            out[:, r0 : r0 + nr] = x2d @ w.T
        return out.reshape(*orig_shape[:-1], vocab_unpadded)

    def cache_stats(self) -> Dict[str, int]:
        return {
            "dense_bos": len(self._dense_bos),
            "expert_bos": len(self._expert_bos),
            "expert_cache_hits": self.expert_cache_hits,
            "expert_cache_misses": self.expert_cache_misses,
        }

    def close(self) -> None:
        for e in self._dense_bos.values():
            e.bo.close()
        self._dense_bos.clear()
        for e in self._expert_bos.values():
            e.bo.close()
        self._expert_bos.clear()
        for _, _, e in self._lm_head_bos:
            e.bo.close()
        self._lm_head_bos.clear()
        self._small_fp32.clear()
        self._cpu_dense.clear()
        self.gguf.close()
