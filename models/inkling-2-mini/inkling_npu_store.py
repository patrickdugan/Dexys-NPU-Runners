"""AMD XDNA2 NPU Weight Store for Inkling-2-Mini (Resident Dense BOs + LRU MoE Expert BO Cache).

Streams directly from a memory-mapped Inkling-2-Mini GGUF (Q8_0 dense + NVFP4/Q5_K/Q8_0 MoE experts),
auto-selects AMD/FLM fused `mm_rtm2_glu.xclbin` (Q4_K + BFP16 8x-MAC + runtime-M, fast native C++
packer) when available with fallback to `dequant.xclbin + mm.xclbin` (Q4_1), and manages a bounded
LRU XRT BO cache for the 128x24 MoE experts so host RAM stays compact and GPU VRAM stays at 0 MiB.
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
        self._use_rtm2 = bool(self.use_npu and backend is not None and getattr(backend, "has_rtm2", False))
        self.max_cached_experts = max_cached_experts
        self.cache_lm_head_npu = cache_lm_head_npu
        self.disk_cache_dir = Path(disk_cache_dir) if disk_cache_dir is not None else None
        if self.disk_cache_dir is not None:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)

        # Cached small F32/BF16 tensors (norms, convs, loop controllers, router, clip, rel_bias)
        self._small_fp32: Dict[str, torch.Tensor] = {}

        # Resident NPU BOs for dense attention projections (24 layers x 6 mats ≈ ~550 MB)
        self._dense_bos: Dict[str, _NpuMatrixEntry] = {}
        self._dense_fused: Dict[Tuple[str, ...], Tuple[Xdna2U8Buffer, int, int, int, List[Tuple[int, int]]]] = {}

        # Bounded LRU cache for MoE expert slices:
        # - In mm_rtm2_glu mode: stores compact plain-RAM Q4_K byte arrays (zero XRT 2x page bloat!)
        #   and streams through reusable pre-allocated XRT scratch BOs (zero alloc/free latency!).
        # - In legacy dequant+mm mode: stores XRT BO entries directly.
        self._expert_bos: "OrderedDict[Tuple[str, int], _NpuMatrixEntry]" = OrderedDict()
        self._expert_q4k: "OrderedDict[Tuple[str, int], Tuple[np.ndarray, int, int, int, int]]" = OrderedDict()
        self._expert_scratch_bo: Optional[Xdna2U8Buffer] = None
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

    def _ensure_expert_scratch(self, nbytes: int) -> Xdna2U8Buffer:
        assert self.backend is not None
        if self._expert_scratch_bo is None or self._expert_scratch_bo.nbytes < nbytes:
            if self._expert_scratch_bo is not None:
                self._expert_scratch_bo.close()
            self._expert_scratch_bo = self.backend.alloc_u8(nbytes)
        return self._expert_scratch_bo

    def _pack_raw_q4k(
        self,
        raw: np.ndarray,
        ggml_type: int,
        N: int,
        K: int,
        scale: float = 1.0,
        cache_key: Optional[str] = None,
    ) -> Tuple[np.ndarray, int, int]:
        """Direct multi-threaded C++ GGML -> reordered Q4_K (zero FP32 intermediate, ~55x faster!)."""
        assert self.backend is not None
        N_pad = _align_up(N, 512)
        K_pad = _align_up(K, 512)
        cache_file = (self.disk_cache_dir / f"{cache_key}.q4k") if (self.disk_cache_dir and cache_key) else None
        if cache_file is not None and cache_file.exists():
            return np.fromfile(cache_file, dtype=np.uint8), N_pad, K_pad
        if ggml_type in (8, 12, 13, 40):
            q4k = self.backend.pack_ggml_to_q4k(raw, ggml_type, N, K, N_pad, K_pad, tensor_scale=scale)
        else:
            from gguf_inkling import dequantize_bytes
            w = torch.from_numpy(dequantize_bytes(raw, ggml_type, (N, K)))
            if scale != 1.0:
                w = w * scale
            q4k = self.backend.pack_q4k_from_fp32(w, N_pad, K_pad)
        if cache_file is not None:
            q4k.tofile(cache_file)
        return q4k, N_pad, K_pad

    def _pack_to_npu_entry(self, w_fp32: torch.Tensor, cache_key: Optional[str] = None) -> _NpuMatrixEntry:
        """Pad [N, K] -> [N_pad, K_pad], quantize (C++ Q4_K for mm_rtm2_glu or Q4_1 fallback), upload to XRT BO."""
        assert self.backend is not None
        N, K = w_fp32.shape
        N_pad = _align_up(N, 512 if self._use_rtm2 else 128)
        K_pad = _align_up(K, 512)
        ext = "q4k" if self._use_rtm2 else "q41"
        cache_file = (self.disk_cache_dir / f"{cache_key}.{ext}") if (self.disk_cache_dir and cache_key) else None
        if cache_file is not None and cache_file.exists():
            reordered = np.fromfile(cache_file, dtype=np.uint8)
        elif self._use_rtm2:
            reordered = self.backend.pack_q4k_from_fp32(w_fp32, N_pad, K_pad)
            if cache_file is not None:
                reordered.tofile(cache_file)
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
            if self._use_rtm2:
                assert self.backend is not None
                raw, gtype, N, K = self.gguf.read_tensor_raw(name)
                q4k, N_pad, K_pad = self._pack_raw_q4k(raw, gtype, N, K, cache_key=name.replace(".", "_"))
                bo = self.backend.alloc_u8(q4k.size)
                bo.copy_from(q4k)
                entry = _NpuMatrixEntry(bo=bo, N=N, K=K, N_pad=N_pad, K_pad=K_pad)
            else:
                w = self.gguf.read_tensor_fp32(name)
                entry = self._pack_to_npu_entry(w, cache_key=name.replace(".", "_"))
            self._dense_bos[name] = entry
        return entry

    def _get_or_load_expert_q4k(self, name: str, expert_idx: int) -> Tuple[np.ndarray, int, int, int, int]:
        """Plain-RAM LRU cache of packed Q4_K expert weights (zero XRT BO allocation/eviction overhead)."""
        key = (name, int(expert_idx))
        item = self._expert_q4k.get(key)
        if item is not None:
            self.expert_cache_hits += 1
            self._expert_q4k.move_to_end(key)
            return item
        self.expert_cache_misses += 1
        if len(self._expert_q4k) >= self.max_cached_experts:
            self._expert_q4k.popitem(last=False)
        raw, gtype, N, K, scale = self.gguf.read_expert_raw(name, expert_idx)
        ck = f"{name.replace('.', '_')}_e{expert_idx}"
        q4k, N_pad, K_pad = self._pack_raw_q4k(raw, gtype, N, K, scale=scale, cache_key=ck)
        item = (q4k, N, K, N_pad, K_pad)
        self._expert_q4k[key] = item
        return item

    def _get_or_load_expert_entry(self, name: str, expert_idx: int) -> _NpuMatrixEntry:
        key = (name, int(expert_idx))
        entry = self._expert_bos.get(key)
        if entry is not None:
            self.expert_cache_hits += 1
            self._expert_bos.move_to_end(key)
            return entry
        self.expert_cache_misses += 1
        if len(self._expert_bos) >= self.max_cached_experts:
            _, old = self._expert_bos.popitem(last=False)
            old.bo.close()
        w = self.gguf.read_expert_fp32(name, expert_idx)
        ck = f"{name.replace('.', '_')}_e{expert_idx}"
        entry = self._pack_to_npu_entry(w, cache_key=ck)
        self._expert_bos[key] = entry
        return entry

    def linear_dense_multi(self, x: torch.Tensor, names: List[str], use_npu: Optional[bool] = None) -> List[torch.Tensor]:
        """Fused C++ multi-projection dispatch for dense projections sharing input X (1 fused XRT BO on mm_rtm2_glu!)."""
        npu = self.use_npu if use_npu is None else use_npu
        if npu and self.backend is not None:
            if self._use_rtm2:
                key = tuple(names)
                fused = self._dense_fused.get(key)
                if fused is None:
                    parts = []
                    slices: List[Tuple[int, int]] = []
                    total_npad = 0
                    K_val, K_pad_val = 0, 0
                    for n in names:
                        raw, gtype, N, K = self.gguf.read_tensor_raw(n)
                        q4k, N_pad, K_pad = self._pack_raw_q4k(raw, gtype, N, K, cache_key=n.replace(".", "_"))
                        parts.append(q4k)
                        slices.append((N, N_pad))
                        total_npad += N_pad
                        K_val, K_pad_val = K, K_pad
                    concat = np.concatenate(parts)
                    fbo = self.backend.alloc_u8(concat.size)
                    fbo.copy_from(concat)
                    fused = (fbo, K_val, K_pad_val, total_npad, slices)
                    self._dense_fused[key] = fused
                fbo, K, K_pad, total_npad, slices = fused
                orig_shape = x.shape
                x2d = x.reshape(-1, K).to(torch.bfloat16)
                if K_pad != K:
                    x2d = F.pad(x2d, (0, K_pad - K))
                y_cat = self.backend.linear_multi_rtm2(x2d, [(fbo, total_npad, 0)], K_pad)[0]
                outs: List[torch.Tensor] = []
                off = 0
                for N_orig, N_pad in slices:
                    outs.append(y_cat[:, off : off + N_orig].reshape(*orig_shape[:-1], N_orig).float())
                    off += N_pad
                return outs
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

    def linear_experts_multi(
        self,
        x: torch.Tensor,
        name: str,
        expert_indices: List[int],
        use_npu: Optional[bool] = None,
    ) -> List[torch.Tensor]:
        """Fused 1-launch multi-expert dispatch for decode T=1 (concatenates all 8 experts into 1 scratch BO!)."""
        npu = self.use_npu if use_npu is None else use_npu
        if npu and self.backend is not None:
            if self._use_rtm2:
                items = [self._get_or_load_expert_q4k(name, e) for e in expert_indices]
                K, K_pad = items[0][2], items[0][4]
                total_bytes = sum(it[0].size for it in items)
                total_npad = sum(it[3] for it in items)
                sbo = self._ensure_expert_scratch(total_bytes)
                off_b = 0
                for q4k, _, _, _, _ in items:
                    nb = q4k.size
                    sbo.view[off_b : off_b + nb] = q4k
                    off_b += nb
                self.backend._dll.xdna2_sync_u8_to_device_range(sbo.handle, total_bytes, 0)
                orig_shape = x.shape
                x2d = x.reshape(-1, K).to(torch.bfloat16)
                if K_pad != K:
                    x2d = F.pad(x2d, (0, K_pad - K))
                y_cat = self.backend.linear_multi_rtm2(x2d, [(sbo, total_npad, 0)], K_pad)[0]
                outs: List[torch.Tensor] = []
                off_n = 0
                for _, N_orig, _, N_pad, _ in items:
                    outs.append(y_cat[:, off_n : off_n + N_orig].reshape(*orig_shape[:-1], N_orig).float())
                    off_n += N_pad
                return outs
            entries = [self._get_or_load_expert_entry(name, e) for e in expert_indices]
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
        return [self.linear_expert(x, name, e, use_npu=False) for e in expert_indices]

    def _dispatch_npu(self, x: torch.Tensor, entry: _NpuMatrixEntry, act_mode: int = 0) -> torch.Tensor:
        assert self.backend is not None
        orig_shape = x.shape
        K = orig_shape[-1]
        assert K == entry.K, f"Input K={K} != weight K={entry.K}"
        x2d = x.reshape(-1, K).to(torch.bfloat16)
        if entry.K_pad != K:
            x2d = F.pad(x2d, (0, entry.K_pad - K))
        if self._use_rtm2:
            y2d = self.backend.linear_multi_rtm2(x2d, [(entry.bo, entry.N_pad, act_mode)], entry.K_pad)[0]
        else:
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
            if self._use_rtm2:
                q4k, N, K, N_pad, K_pad = self._get_or_load_expert_q4k(name, expert_idx)
                sbo = self._ensure_expert_scratch(q4k.size)
                sbo.copy_from_partial(q4k)
                orig_shape = x.shape
                x2d = x.reshape(-1, K).to(torch.bfloat16)
                if K_pad != K:
                    x2d = F.pad(x2d, (0, K_pad - K))
                y2d = self.backend.linear_multi_rtm2(x2d, [(sbo, N_pad, 0)], K_pad)[0]
                if N_pad != N:
                    y2d = y2d[:, :N]
                return y2d.reshape(*orig_shape[:-1], N).float()
            entry = self._get_or_load_expert_entry(name, expert_idx)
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
            K_pad = self._lm_head_bos[0][2].K_pad
            x_bf = x2d.to(torch.bfloat16)
            if K_pad != K:
                x_bf = F.pad(x_bf, (0, K_pad - K))
            projs = [(e.bo, e.N_pad, 0) for _, _, e in self._lm_head_bos]
            chunks = (
                self.backend.linear_multi_rtm2(x_bf, projs, K_pad)
                if self._use_rtm2
                else self.backend.linear_multi_fast(x_bf, projs, K_pad)
            )
            for (r0, valid_nr, _), y_ch in zip(self._lm_head_bos, chunks):
                out[:, r0 : r0 + valid_nr] = y_ch[:, :valid_nr].float()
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
            "dense_bos": len(self._dense_bos) + len(self._dense_fused),
            "expert_bos": len(self._expert_q4k) if self._use_rtm2 else len(self._expert_bos),
            "expert_cache_hits": self.expert_cache_hits,
            "expert_cache_misses": self.expert_cache_misses,
        }

    def close(self) -> None:
        for e in self._dense_bos.values():
            e.bo.close()
        self._dense_bos.clear()
        for fbo, _, _, _, _ in self._dense_fused.values():
            fbo.close()
        self._dense_fused.clear()
        for e in self._expert_bos.values():
            e.bo.close()
        self._expert_bos.clear()
        self._expert_q4k.clear()
        if self._expert_scratch_bo is not None:
            self._expert_scratch_bo.close()
            self._expert_scratch_bo = None
        for _, _, e in self._lm_head_bos:
            e.bo.close()
        self._lm_head_bos.clear()
        self._small_fp32.clear()
        self._cpu_dense.clear()
        self.gguf.close()
