"""Compact Q4_1 / Q8_0 NPU Deli-Slice Weight Store (resident XRT BOs + exact CPU reference)."""
from __future__ import annotations

import json
import mmap
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from npu_deli.q4_1 import dequant_q4_1_nx
from npu_deli.xdna2_backend import Xdna2DeliBackend, Xdna2U8Buffer


class DeliWeightStore:
    """Loads a converted Q4_1 NPU checkpoint and dispatches individual linear slices on XDNA2 or CPU ref."""

    def __init__(
        self,
        model_dir: Path,
        backend: Optional[Xdna2DeliBackend] = None,
        preload_npu_bos: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.backend = backend
        self.manifest = json.loads((self.model_dir / "manifest.json").read_text(encoding="utf-8"))
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.scalars: Dict[str, torch.Tensor] = torch.load(
            self.model_dir / "scalars.pt", map_location="cpu", weights_only=True
        )

        # Memory-map weights_q4_1.bin and embed_q8_0
        self._w_file = open(self.model_dir / "weights_q4_1.bin", "rb")
        self._w_mm = mmap.mmap(self._w_file.fileno(), 0, access=mmap.ACCESS_READ)

        emb = self.manifest["embed_q8_0"]
        vocab, hidden = emb["shape"]
        self._emb_group = emb["group_size"]
        self._emb_q = np.memmap(self.model_dir / "embed_q8_0.bin", dtype=np.int8, mode="r", shape=(vocab, hidden))
        self._emb_s = np.memmap(
            self.model_dir / "embed_q8_0_scales.bin",
            dtype=np.float16,
            mode="r",
            shape=(vocab, hidden // self._emb_group),
        )

        self._q4_bos: Dict[str, Xdna2U8Buffer] = {}
        self._lm_head_chunks: list[tuple[int, int, Xdna2U8Buffer]] = []

        if self.backend is not None and preload_npu_bos:
            self._preload_all_bos()

    def _raw_q4_slice(self, name: str) -> tuple[np.ndarray, int, int]:
        meta = self.manifest["q4_matrices"][name]
        N, K = meta["shape"]
        off, nb = meta["offset"], meta["nbytes"]
        view = np.frombuffer(self._w_mm, dtype=np.uint8, count=nb, offset=off)
        return view, N, K

    def _preload_all_bos(self) -> None:
        assert self.backend is not None
        for name in self.manifest["q4_matrices"]:
            if name == "lm_head.weight":
                self._preload_lm_head_chunks(chunk_rows=8192)
                continue
            view, N, K = self._raw_q4_slice(name)
            bo = self.backend.alloc_u8(view.size)
            bo.copy_from(view)
            self._q4_bos[name] = bo

    def _preload_lm_head_chunks(self, chunk_rows: int = 8192) -> None:
        assert self.backend is not None
        view, N, K = self._raw_q4_slice("lm_head.weight")
        # Each 64 rows = 2 vertical_blocks * (K/256) * 5120 bytes
        bytes_per_row = (K // 256) * 5120 // 32
        assert chunk_rows % 128 == 0
        self._lm_head_chunks.clear()
        for r0 in range(0, N, chunk_rows):
            r1 = min(r0 + chunk_rows, N)
            nr = r1 - r0
            b0 = r0 * bytes_per_row
            b1 = r1 * bytes_per_row
            bo = self.backend.alloc_u8(b1 - b0)
            bo.copy_from(view[b0:b1])
            self._lm_head_chunks.append((r0, nr, bo))

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Exact Q8_0 embedding lookup -> BF16 [B, S, H]."""
        ids_np = input_ids.detach().cpu().numpy()
        q = torch.from_numpy(np.array(self._emb_q[ids_np], dtype=np.int8))
        s = torch.from_numpy(np.array(self._emb_s[ids_np], dtype=np.float16)).to(torch.float32)
        orig_shape = q.shape
        q = q.to(torch.float32).reshape(*orig_shape[:-1], -1, self._emb_group)
        out = (q * s.unsqueeze(-1)).reshape(orig_shape)
        return out.to(torch.bfloat16)

    def dequant_matrix_cpu(self, name: str, row_start: int = 0, row_count: Optional[int] = None) -> torch.Tensor:
        """Exact CPU dequantization of stored reordered Q4_1 matrix -> FP32 [row_count, K]."""
        view, N, K = self._raw_q4_slice(name)
        u_blocks = K // 256
        p_blocks = N // 32
        # Inverse of reorder_q4_1_for_dequant(vertical_blocks=2, interleave_bytes=0):
        # stored: [p//2, u, 2, 5120] -> original: [p//2, 2, u, 5120] -> [p, u, 5120]
        if row_count is None:
            row_count = N - row_start
        assert row_start % 64 == 0 and row_count % 64 == 0
        p0, p1 = row_start // 32, (row_start + row_count) // 32
        bytes_per_pair = u_blocks * 2 * 5120
        sub = view[(p0 // 2) * bytes_per_pair : (p1 // 2) * bytes_per_pair]
        blocks = sub.reshape((p1 - p0) // 2, u_blocks, 2, 5120).transpose(0, 2, 1, 3).reshape(p1 - p0, u_blocks, 5120)
        return dequant_q4_1_nx(blocks)

    def linear(
        self,
        x: torch.Tensor,
        name: str,
        act_mode: int = 0,
        use_npu: bool = True,
    ) -> torch.Tensor:
        """Execute one deli-sliced linear projection Y = act(X @ W^T) on AMD XDNA2 NPU (or CPU ref)."""
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        meta = self.manifest["q4_matrices"][name]
        N, K_w = meta["shape"]
        assert K == K_w, f"{name}: input K={K} != weight K={K_w}"

        if use_npu and self.backend is not None:
            bo = self._q4_bos[name]
            y2d = self.backend.linear_batched_q4_1(x2d, bo, K, N, act_mode=act_mode)
        else:
            w = self.dequant_matrix_cpu(name).to(torch.bfloat16)
            y2d = (x2d.to(torch.bfloat16).float() @ w.float().T)
            if act_mode == 2:
                y2d = torch.nn.functional.silu(y2d)
            y2d = y2d.to(torch.bfloat16)
        return y2d.reshape(*orig_shape[:-1], N)

    def linear_multi(
        self,
        x: torch.Tensor,
        names: list[str],
        act_modes: Optional[list[int]] = None,
        use_npu: bool = True,
    ) -> list[torch.Tensor]:
        """Fused non-mechinterp dispatch for multiple projections sharing input X (syncs X ONCE)."""
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        acts = act_modes if act_modes is not None else [0] * len(names)
        if use_npu and self.backend is not None:
            projs = []
            for name, act in zip(names, acts):
                N, K_w = self.manifest["q4_matrices"][name]["shape"]
                assert K == K_w, f"{name}: input K={K} != weight K={K_w}"
                projs.append((self._q4_bos[name], N, act))
            outs = self.backend.linear_multi_fast(x2d, projs, K)
            return [y.reshape(*orig_shape[:-1], y.shape[-1]) for y in outs]
        return [self.linear(x, name, act_mode=act, use_npu=False) for name, act in zip(names, acts)]

    def lm_head(self, x: torch.Tensor, use_npu: bool = True) -> torch.Tensor:
        """Execute chunked lm_head projection on AMD XDNA2 NPU (single input sync!) or CPU ref -> FP32 [..., vocab]."""
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        N, K_w = self.manifest["q4_matrices"]["lm_head.weight"]["shape"]
        assert K == K_w

        out = torch.empty((M, N), dtype=torch.float32)
        if use_npu and self.backend is not None:
            projs = [(bo, nr, 0) for _, nr, bo in self._lm_head_chunks]
            chunks = self.backend.linear_multi_fast(x2d, projs, K)
            for (r0, nr, _), y_chunk in zip(self._lm_head_chunks, chunks):
                out[:, r0 : r0 + nr] = y_chunk.float()
        else:
            chunk = 8192
            xf = x2d.to(torch.bfloat16).float()
            for r0 in range(0, N, chunk):
                nr = min(chunk, N - r0)
                w = self.dequant_matrix_cpu("lm_head.weight", r0, nr).to(torch.bfloat16).float()
                out[:, r0 : r0 + nr] = xf @ w.T
        return out.reshape(*orig_shape[:-1], N)

    def close(self) -> None:
        for bo in self._q4_bos.values():
            bo.close()
        self._q4_bos.clear()
        for _, _, bo in self._lm_head_chunks:
            bo.close()
        self._lm_head_chunks.clear()
        if getattr(self, "_w_mm", None):
            self._w_mm.close()
            self._w_mm = None
        if getattr(self, "_w_file", None):
            self._w_file.close()
            self._w_file = None
