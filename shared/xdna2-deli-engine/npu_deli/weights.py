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
        stream_layers: bool = False,
        preload_fused_groups: Optional[list[list[str]]] = None,
        preload_glu_pairs: Optional[list[tuple[str, str]]] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.backend = backend
        self.manifest = json.loads((self.model_dir / "manifest.json").read_text(encoding="utf-8"))
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.scalars: Dict[str, torch.Tensor] = torch.load(
            self.model_dir / "scalars.pt", map_location="cpu", weights_only=True
        )

        # Memory-map weights_q4_1.bin and optional embed_q8_0 (continuous weight-space models like Theta have none)
        self._w_file = open(self.model_dir / "weights_q4_1.bin", "rb")
        self._w_mm = mmap.mmap(self._w_file.fileno(), 0, access=mmap.ACCESS_READ)

        emb = self.manifest.get("embed_q8_0")
        if emb:
            vocab, hidden = emb["shape"]
            self._emb_group = emb["group_size"]
            self._emb_q = np.memmap(self.model_dir / "embed_q8_0.bin", dtype=np.int8, mode="r", shape=(vocab, hidden))
            self._emb_s = np.memmap(
                self.model_dir / "embed_q8_0_scales.bin",
                dtype=np.float16,
                mode="r",
                shape=(vocab, hidden // self._emb_group),
            )
        else:
            self._emb_group = 32
            self._emb_q = None
            self._emb_s = None

        self._q4_bos: Dict[str, Xdna2U8Buffer] = {}
        self._q4_npad: Dict[str, int] = {}
        self._fused_bos: Dict[tuple[str, ...], tuple[Xdna2U8Buffer, int, list[tuple[int, int]]]] = {}
        self._glu_bos: Dict[tuple[str, str], tuple[Xdna2U8Buffer, int, int]] = {}
        self._lm_head_chunks: list[tuple[int, int, int, Xdna2U8Buffer]] = []
        self._scratch_bos: Dict[int, Xdna2U8Buffer] = {}
        self._stream_layers: bool = bool(stream_layers)
        self._use_rtm2: bool = bool(self.backend is not None and getattr(self.backend, "has_rtm2", False))

        if self.backend is not None and preload_npu_bos and not self._stream_layers:
            self._preload_all_bos(
                preload_fused_groups=preload_fused_groups,
                preload_glu_pairs=preload_glu_pairs,
            )

    def _raw_q4_slice(self, name: str) -> tuple[np.ndarray, int, int]:
        meta = self.manifest["q4_matrices"][name]
        N, K = meta["shape"]
        off, nb = meta["offset"], meta["nbytes"]
        view = np.frombuffer(self._w_mm, dtype=np.uint8, count=nb, offset=off)
        return view, N, K

    def _get_scratch_bo(self, nbytes: int) -> Xdna2U8Buffer:
        assert self.backend is not None
        bo = self._scratch_bos.get(nbytes)
        if bo is None:
            bo = self.backend.alloc_u8(nbytes)
            self._scratch_bos[nbytes] = bo
        return bo

    def _pack_q4k_view(self, name: str) -> tuple[np.ndarray, int, int, int]:
        assert self.backend is not None
        view, N, K = self._raw_q4_slice(name)
        N_pad = ((N + 511) // 512) * 512
        q4k = self.backend.convert_q4_1_reordered_to_q4k(view, N, K, N_pad)
        return q4k, N, K, N_pad

    def _preload_all_bos(
        self,
        preload_fused_groups: Optional[list[list[str]]] = None,
        preload_glu_pairs: Optional[list[tuple[str, str]]] = None,
    ) -> None:
        assert self.backend is not None
        consumed: set[str] = set()
        if self._use_rtm2 and preload_fused_groups:
            for grp in preload_fused_groups:
                if not all(n in self.manifest["q4_matrices"] for n in grp):
                    continue
                parts = []
                slices: list[tuple[int, int]] = []
                total_npad = 0
                for n in grp:
                    q4k, N_orig, _, N_pad = self._pack_q4k_view(n)
                    parts.append(q4k)
                    slices.append((N_orig, N_pad))
                    total_npad += N_pad
                concat = np.concatenate(parts)
                fbo = self.backend.alloc_u8(concat.size)
                fbo.copy_from(concat)
                self._fused_bos[tuple(grp)] = (fbo, total_npad, slices)
                consumed.update(grp)

        if self._use_rtm2 and preload_glu_pairs:
            for gate_name, up_name in preload_glu_pairs:
                if gate_name not in self.manifest["q4_matrices"] or up_name not in self.manifest["q4_matrices"]:
                    continue
                b_g, Ng, Kg, N_pad = self._pack_q4k_view(gate_name)
                b_u, Nu, Ku, N_pad_u = self._pack_q4k_view(up_name)
                if Ng != Nu or Kg != Ku or N_pad != N_pad_u or (N_pad % 64) != 0:
                    continue
                cb = Kg // 256
                g32 = b_g.reshape(N_pad // 64, cb, 2, 4736).transpose(0, 2, 1, 3).reshape(N_pad // 32, cb, 4736)
                u32 = b_u.reshape(N_pad // 64, cb, 2, 4736).transpose(0, 2, 1, 3).reshape(N_pad // 32, cb, 4736)
                inter = np.stack([u32, g32], axis=2).reshape(-1)
                fbo = self.backend.alloc_u8(inter.size)
                fbo.copy_from(inter)
                self._glu_bos[(gate_name, up_name)] = (fbo, Ng, 2 * N_pad)
                consumed.add(gate_name)
                consumed.add(up_name)

        for name in self.manifest["q4_matrices"]:
            if name in consumed:
                continue
            if name == "lm_head.weight":
                self._preload_lm_head_chunks(chunk_rows=32768 if self._use_rtm2 else 8192)
                continue
            view, N, K = self._raw_q4_slice(name)
            if self._use_rtm2:
                N_pad = ((N + 511) // 512) * 512
                q4k = self.backend.convert_q4_1_reordered_to_q4k(view, N, K, N_pad)
                bo = self.backend.alloc_u8(q4k.size)
                bo.copy_from(q4k)
                self._q4_bos[name] = bo
                self._q4_npad[name] = N_pad
            else:
                bo = self.backend.alloc_u8(view.size)
                bo.copy_from(view)
                self._q4_bos[name] = bo
                self._q4_npad[name] = N

    def _preload_lm_head_chunks(self, chunk_rows: int = 8192) -> None:
        assert self.backend is not None
        view, N, K = self._raw_q4_slice("lm_head.weight")
        # Each 64 rows = 2 vertical_blocks * (K/256) * 5120 bytes
        bytes_per_row = (K // 256) * 5120 // 32
        assert chunk_rows % 512 == 0
        self._lm_head_chunks.clear()
        for r0 in range(0, N, chunk_rows):
            r1 = min(r0 + chunk_rows, N)
            nr = r1 - r0
            b0 = r0 * bytes_per_row
            b1 = r1 * bytes_per_row
            if self._use_rtm2:
                nr_pad = ((nr + 511) // 512) * 512
                q4k = self.backend.convert_q4_1_reordered_to_q4k(view[b0:b1], nr, K, nr_pad)
                bo = self.backend.alloc_u8(q4k.size)
                bo.copy_from(q4k)
                self._lm_head_chunks.append((r0, nr, nr_pad, bo))
            else:
                bo = self.backend.alloc_u8(b1 - b0)
                bo.copy_from(view[b0:b1])
                self._lm_head_chunks.append((r0, nr, nr, bo))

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
        N_orig, K_orig = meta.get("orig_shape", [N, K_w])
        if K == K_orig and K < K_w:
            x2d = torch.nn.functional.pad(x2d, (0, K_w - K))
            K = K_w
        assert K == K_w, f"{name}: input K={K} != weight K={K_w}"

        if use_npu and self.backend is not None:
            if name in self._q4_bos:
                bo = self._q4_bos[name]
                if self._use_rtm2:
                    N_pad = self._q4_npad[name]
                    y2d = self.backend.linear_multi_rtm2(x2d, [(bo, N_pad, act_mode)], K)[0]
                    if N_pad != N:
                        y2d = y2d[:, :N]
                else:
                    y2d = self.backend.linear_batched_q4_1(x2d, bo, K, N, act_mode=act_mode)
            else:
                # On-demand streaming BO mode (~150 MB RAM total!)
                if self._use_rtm2:
                    q4k, _, _, N_pad = self._pack_q4k_view(name)
                    bo = self._get_scratch_bo(q4k.size)
                    bo.copy_from(q4k)
                    y2d = self.backend.linear_multi_rtm2(x2d, [(bo, N_pad, act_mode)], K)[0]
                    if N_pad != N:
                        y2d = y2d[:, :N]
                else:
                    view, _, _ = self._raw_q4_slice(name)
                    bo = self._get_scratch_bo(view.size)
                    bo.copy_from(view)
                    y2d = self.backend.linear_batched_q4_1(x2d, bo, K, N, act_mode=act_mode)
        else:
            w = self.dequant_matrix_cpu(name).to(torch.bfloat16)
            y2d = (x2d.to(torch.bfloat16).float() @ w.float().T)
            if act_mode == 2:
                y2d = torch.nn.functional.silu(y2d)
            y2d = y2d.to(torch.bfloat16)
        if N_orig != N:
            y2d = y2d[:, :N_orig]
        return y2d.reshape(*orig_shape[:-1], N_orig)

    def fuse_projections(self, groups: list[list[str]], drop_originals: bool = True) -> int:
        """Concatenate sibling Q4_K BOs along N into a single XRT BO (3-4 launches -> 1 launch on mm_rtm2_glu)."""
        if not (self._use_rtm2 and self.backend is not None):
            return 0
        fused_count = 0
        for grp in groups:
            key = tuple(grp)
            if key in self._fused_bos or not all(n in self._q4_bos for n in grp):
                continue
            Ks = {self.manifest["q4_matrices"][n]["shape"][1] for n in grp}
            if len(Ks) != 1:
                continue
            parts = []
            slices: list[tuple[int, int]] = []
            total_npad = 0
            for n in grp:
                bo = self._q4_bos[n]
                N_orig = self.manifest["q4_matrices"][n]["shape"][0]
                N_pad = self._q4_npad[n]
                parts.append(bo.view)
                slices.append((N_orig, N_pad))
                total_npad += N_pad
            concat = np.concatenate(parts)
            fbo = self.backend.alloc_u8(concat.size)
            fbo.copy_from(concat)
            self._fused_bos[key] = (fbo, total_npad, slices)
            if drop_originals:
                for n in grp:
                    self._q4_bos.pop(n).close()
            fused_count += 1
        return fused_count

    def fuse_glu(self, gate_name: str, up_name: str, drop_originals: bool = True) -> bool:
        """Interleave [up_32, gate_32] Q4_K blocks into ONE BO for native on-NPU SwiGLU (act_mode=3, cos=0.999999)."""
        if not (self._use_rtm2 and self.backend is not None):
            return False
        key = (gate_name, up_name)
        if key in self._glu_bos or gate_name not in self._q4_bos or up_name not in self._q4_bos:
            return False
        Ng, Kg = self.manifest["q4_matrices"][gate_name]["shape"]
        Nu, Ku = self.manifest["q4_matrices"][up_name]["shape"]
        N_pad = self._q4_npad[gate_name]
        if Ng != Nu or Kg != Ku or N_pad != self._q4_npad[up_name] or (N_pad % 64) != 0:
            return False
        cb = Kg // 256
        b_g = self._q4_bos[gate_name].view
        b_u = self._q4_bos[up_name].view
        g32 = b_g.reshape(N_pad // 64, cb, 2, 4736).transpose(0, 2, 1, 3).reshape(N_pad // 32, cb, 4736)
        u32 = b_u.reshape(N_pad // 64, cb, 2, 4736).transpose(0, 2, 1, 3).reshape(N_pad // 32, cb, 4736)
        inter = np.stack([u32, g32], axis=2).reshape(-1)
        fbo = self.backend.alloc_u8(inter.size)
        fbo.copy_from(inter)
        self._glu_bos[key] = (fbo, Ng, 2 * N_pad)
        if drop_originals:
            self._q4_bos.pop(gate_name).close()
            self._q4_bos.pop(up_name).close()
        return True

    def linear_glu(
        self,
        x: torch.Tensor,
        gate_name: str,
        up_name: str,
        use_npu: bool = True,
    ) -> torch.Tensor:
        """Execute fused SwiGLU: silu(X @ W_gate^T) * (X @ W_up^T) in ONE XDNA2 AIE kernel launch."""
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        meta_g = self.manifest["q4_matrices"][gate_name]
        Ng_pad, Kg_w = meta_g["shape"]
        Ng_orig, Kg_orig = meta_g.get("orig_shape", [Ng_pad, Kg_w])
        if K == Kg_orig and K < Kg_w:
            x2d = torch.nn.functional.pad(x2d, (0, Kg_w - K))
            K = Kg_w
        key = (gate_name, up_name)
        if use_npu and self.backend is not None and key in self._glu_bos:
            fbo, N_stored, N_total = self._glu_bos[key]
            y2d = self.backend.linear_multi_rtm2(x2d, [(fbo, N_total, 3)], K)[0]
            if y2d.shape[-1] != Ng_orig:
                y2d = y2d[:, :Ng_orig]
            return y2d.reshape(*orig_shape[:-1], Ng_orig)
        if use_npu and self.backend is not None and self._use_rtm2 and self._stream_layers:
            b_g, Ng, Kg, N_pad = self._pack_q4k_view(gate_name)
            b_u, Nu, Ku, N_pad_u = self._pack_q4k_view(up_name)
            if Ng == Nu and Kg == Ku and N_pad == N_pad_u and (N_pad % 64) == 0:
                cb = Kg // 256
                g32 = b_g.reshape(N_pad // 64, cb, 2, 4736).transpose(0, 2, 1, 3).reshape(N_pad // 32, cb, 4736)
                u32 = b_u.reshape(N_pad // 64, cb, 2, 4736).transpose(0, 2, 1, 3).reshape(N_pad // 32, cb, 4736)
                inter = np.stack([u32, g32], axis=2).reshape(-1)
                fbo = self._get_scratch_bo(inter.size)
                fbo.copy_from(inter)
                y2d = self.backend.linear_multi_rtm2(x2d, [(fbo, 2 * N_pad, 3)], K)[0]
                if y2d.shape[-1] != Ng_orig:
                    y2d = y2d[:, :Ng_orig]
                return y2d.reshape(*orig_shape[:-1], Ng_orig)
        gate, up = self.linear_multi(x, [gate_name, up_name], act_modes=[2, 0], use_npu=use_npu)
        return (gate.float() * up.float()).to(torch.bfloat16)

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
            key = tuple(names)
            if self._use_rtm2 and key in self._fused_bos and all(a == 0 for a in acts):
                fbo, total_npad, slices = self._fused_bos[key]
                y_cat = self.backend.linear_multi_rtm2(x2d, [(fbo, total_npad, 0)], K)[0]
                outs: list[torch.Tensor] = []
                off = 0
                for N_orig, N_pad in slices:
                    outs.append(y_cat[:, off : off + N_orig].reshape(*orig_shape[:-1], N_orig))
                    off += N_pad
                return outs
            if self._use_rtm2 and self._stream_layers and all(a == 0 for a in acts):
                parts = []
                slices_s: list[tuple[int, int]] = []
                total_npad = 0
                for n in names:
                    q4k, N_orig, K_w, N_pad = self._pack_q4k_view(n)
                    assert K == K_w, f"{n}: input K={K} != weight K={K_w}"
                    parts.append(q4k)
                    slices_s.append((N_orig, N_pad))
                    total_npad += N_pad
                concat = np.concatenate(parts)
                fbo = self._get_scratch_bo(concat.size)
                fbo.copy_from(concat)
                y_cat = self.backend.linear_multi_rtm2(x2d, [(fbo, total_npad, 0)], K)[0]
                outs_s: list[torch.Tensor] = []
                off = 0
                for N_orig, N_pad in slices_s:
                    outs_s.append(y_cat[:, off : off + N_orig].reshape(*orig_shape[:-1], N_orig))
                    off += N_pad
                return outs_s
            projs = []
            orig_Ns = []
            for name, act in zip(names, acts):
                N, K_w = self.manifest["q4_matrices"][name]["shape"]
                assert K == K_w, f"{name}: input K={K} != weight K={K_w}"
                orig_Ns.append(N)
                projs.append((self._q4_bos[name], self._q4_npad[name], act))
            if self._use_rtm2:
                outs = self.backend.linear_multi_rtm2(x2d, projs, K)
            else:
                outs = self.backend.linear_multi_fast(x2d, projs, K)
            return [
                (y[:, :N] if y.shape[-1] != N else y).reshape(*orig_shape[:-1], N)
                for y, N in zip(outs, orig_Ns)
            ]
        return [self.linear(x, name, act_mode=act, use_npu=False) for name, act in zip(names, acts)]

    def linear_fused_raw(self, x2d_bf16: torch.Tensor, names: list[str]) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Execute a pre-fused Q4_K BO and return the contiguous concatenated BF16 output + (N_orig, N_pad) slices."""
        assert self._use_rtm2 and self.backend is not None
        fbo, total_npad, slices = self._fused_bos[tuple(names)]
        K = x2d_bf16.shape[-1]
        y_cat = self.backend.linear_multi_rtm2(x2d_bf16, [(fbo, total_npad, 0)], K)[0]
        return y_cat, slices

    def lm_head_topk(
        self,
        x: torch.Tensor,
        top_k: int = 1,
        logit_scale: float = 1.0,
        logit_scale_vec: Optional[torch.Tensor] = None,
        use_npu: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-allocation streaming BF16 lm_head top-k on XDNA2 NPU -> (vals_f32 [..., top_k], ids_i32 [..., top_k])."""
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        if use_npu and self.backend is not None and self._use_rtm2:
            lsv = logit_scale_vec.detach().to(device="cpu", dtype=torch.float32).contiguous() if logit_scale_vec is not None else None
            vals, ids = self.backend.lm_head_topk_rtm2(
                x2d, self._lm_head_chunks, K, top_k=top_k, logit_scale=logit_scale, logit_scale_vec=lsv,
            )
            return vals.reshape(*orig_shape[:-1], top_k), ids.reshape(*orig_shape[:-1], top_k)
        logits = self.lm_head(x, use_npu=use_npu)
        logits = logits * (logit_scale_vec if logit_scale_vec is not None else logit_scale)
        tv = torch.topk(logits, k=top_k, dim=-1)
        return tv.values.float(), tv.indices.to(torch.int32)

    def lm_head_top1_entropy(
        self,
        x: torch.Tensor,
        use_npu: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chunked streaming lm_head -> (argmax_id [...,], top1_prob [...,], shannon_entropy [...,]).

        Computes exact online softmax + Shannon entropy directly across NPU lm_head chunks
        without materializing the full [M, V] FP32 logits matrix (ideal for block-diffusion
        samplers like Basil-1B).
        """
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        N, K_w = self.manifest["q4_matrices"]["lm_head.weight"]["shape"]
        assert K == K_w

        m_glob = torch.full((M,), float("-inf"), dtype=torch.float32)
        l_glob = torch.zeros((M,), dtype=torch.float32)
        d_glob = torch.zeros((M,), dtype=torch.float32)  # sum((x - m_glob) * exp(x - m_glob))
        idx_glob = torch.zeros((M,), dtype=torch.long)

        def _accumulate_chunk(y_f32: torch.Tensor, r0: int) -> None:
            nonlocal m_glob, l_glob, d_glob, idx_glob
            mc, ic = y_f32.max(dim=-1)
            ic = ic + r0
            shifted = y_f32 - mc.unsqueeze(-1)
            ec = torch.exp(shifted)
            lc = ec.sum(dim=-1)
            dc = (ec * shifted).sum(dim=-1)

            m_new = torch.maximum(m_glob, mc)
            better = mc > m_glob
            tied = (mc == m_glob) & (ic < idx_glob)
            idx_glob = torch.where(better | tied, ic, idx_glob)

            w_old = torch.where(l_glob > 0, torch.exp(m_glob - m_new), torch.zeros_like(m_new))
            w_cur = torch.exp(mc - m_new)
            d_old = torch.where(l_glob > 0, w_old * (d_glob + (m_glob - m_new) * l_glob), torch.zeros_like(m_new))
            d_cur = w_cur * (dc + (mc - m_new) * lc)
            l_glob = l_glob * w_old + lc * w_cur
            d_glob = d_old + d_cur
            m_glob = m_new

        if use_npu and self.backend is not None:
            projs = [(bo, nr_pad, 0) for _, _, nr_pad, bo in self._lm_head_chunks]
            if self._use_rtm2:
                chunks = self.backend.linear_multi_rtm2(x2d, projs, K)
            else:
                chunks = self.backend.linear_multi_fast(x2d, projs, K)
            for (r0, nr, _, _), y_chunk in zip(self._lm_head_chunks, chunks):
                _accumulate_chunk(y_chunk[:, :nr].float(), r0)
        else:
            chunk = 8192
            xf = x2d.to(torch.bfloat16).float()
            for r0 in range(0, N, chunk):
                nr = min(chunk, N - r0)
                w = self.dequant_matrix_cpu("lm_head.weight", r0, nr).to(torch.bfloat16).float()
                _accumulate_chunk(xf @ w.T, r0)

        l_safe = l_glob.clamp_min(1e-12)
        score = 1.0 / l_safe
        ent = (torch.log(l_safe) - d_glob / l_safe).clamp_min(0.0)
        out_shape = orig_shape[:-1]
        return idx_glob.reshape(out_shape), score.reshape(out_shape), ent.reshape(out_shape)

    def lm_head_top2_entropy(
        self,
        x: torch.Tensor,
        use_npu: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chunked streaming lm_head -> (id1, p1, id2, p2, shannon_entropy) for DUO Order-DAG / Top-2 Token-Tree.

        Computes exact online softmax, top-2 token IDs/probabilities, and Shannon entropy across NPU
        lm_head chunks without materializing the full [M, V] FP32 logits tensor.
        """
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        N, K_w = self.manifest["q4_matrices"]["lm_head.weight"]["shape"]
        assert K == K_w

        m1 = torch.full((M,), float("-inf"), dtype=torch.float32)
        m2 = torch.full((M,), float("-inf"), dtype=torch.float32)
        idx1 = torch.full((M,), N + 1, dtype=torch.long)
        idx2 = torch.full((M,), N + 1, dtype=torch.long)
        l_glob = torch.zeros((M,), dtype=torch.float32)
        d_glob = torch.zeros((M,), dtype=torch.float32)

        def _accumulate_chunk(y_f32: torch.Tensor, r0: int) -> None:
            nonlocal m1, m2, idx1, idx2, l_glob, d_glob
            nr = y_f32.shape[-1]
            if nr >= 2:
                tv = torch.topk(y_f32, k=2, dim=-1, largest=True, sorted=True)
                mc1 = tv.values[:, 0]
                ic1 = tv.indices[:, 0].to(torch.long) + r0
                mc2 = tv.values[:, 1]
                ic2 = tv.indices[:, 1].to(torch.long) + r0
            else:
                mc1 = y_f32[:, 0]
                ic1 = torch.full((M,), r0, dtype=torch.long)
                mc2 = torch.full((M,), float("-inf"), dtype=torch.float32)
                ic2 = torch.full((M,), N + 1, dtype=torch.long)

            shifted = y_f32 - mc1.unsqueeze(-1)
            ec = torch.exp(shifted)
            lc = ec.sum(dim=-1)
            dc = (ec * shifted).sum(dim=-1)

            m1_new = torch.maximum(m1, mc1)
            w_old = torch.where(l_glob > 0, torch.exp(m1 - m1_new), torch.zeros_like(m1_new))
            w_cur = torch.exp(mc1 - m1_new)
            d_old = torch.where(l_glob > 0, w_old * (d_glob + (m1 - m1_new) * l_glob), torch.zeros_like(m1_new))
            d_cur = w_cur * (dc + (mc1 - m1_new) * lc)
            l_glob = l_glob * w_old + lc * w_cur
            d_glob = d_old + d_cur

            new_beats_1 = (mc1 > m1) | ((mc1 == m1) & (ic1 < idx1))
            cand2_a = (m1 > mc2) | ((m1 == mc2) & (idx1 < ic2))
            m2_if_new1 = torch.where(cand2_a, m1, mc2)
            i2_if_new1 = torch.where(cand2_a, idx1, ic2)
            cand2_b = (mc1 > m2) | ((mc1 == m2) & (ic1 < idx2))
            m2_if_old1 = torch.where(cand2_b, mc1, m2)
            i2_if_old1 = torch.where(cand2_b, ic1, idx2)

            m2 = torch.where(new_beats_1, m2_if_new1, m2_if_old1)
            idx2 = torch.where(new_beats_1, i2_if_new1, i2_if_old1)
            idx1 = torch.where(new_beats_1, ic1, idx1)
            m1 = m1_new

        if use_npu and self.backend is not None:
            projs = [(bo, nr_pad, 0) for _, _, nr_pad, bo in self._lm_head_chunks]
            if self._use_rtm2:
                chunks = self.backend.linear_multi_rtm2(x2d, projs, K)
            else:
                chunks = self.backend.linear_multi_fast(x2d, projs, K)
            for (r0, nr, _, _), y_chunk in zip(self._lm_head_chunks, chunks):
                _accumulate_chunk(y_chunk[:, :nr].float(), r0)
        else:
            chunk = 8192
            xf = x2d.to(torch.bfloat16).float()
            for r0 in range(0, N, chunk):
                nr = min(chunk, N - r0)
                w = self.dequant_matrix_cpu("lm_head.weight", r0, nr).to(torch.bfloat16).float()
                _accumulate_chunk(xf @ w.T, r0)

        l_safe = l_glob.clamp_min(1e-12)
        p1 = 1.0 / l_safe
        p2 = torch.exp((m2 - m1).clamp(max=0.0)) / l_safe
        ent = (torch.log(l_safe) - d_glob / l_safe).clamp_min(0.0)
        idx1 = torch.where(idx1 < N, idx1, torch.zeros_like(idx1))
        idx2 = torch.where(idx2 < N, idx2, torch.zeros_like(idx2))
        out_shape = orig_shape[:-1]
        return (
            idx1.reshape(out_shape),
            p1.reshape(out_shape),
            idx2.reshape(out_shape),
            p2.reshape(out_shape),
            ent.reshape(out_shape),
        )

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
            projs = [(bo, nr_pad, 0) for _, _, nr_pad, bo in self._lm_head_chunks]
            if self._use_rtm2:
                chunks = self.backend.linear_multi_rtm2(x2d, projs, K)
            else:
                chunks = self.backend.linear_multi_fast(x2d, projs, K)
            for (r0, nr, _, _), y_chunk in zip(self._lm_head_chunks, chunks):
                out[:, r0 : r0 + nr] = y_chunk[:, :nr].float()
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
        for fbo, _, _ in self._fused_bos.values():
            fbo.close()
        self._fused_bos.clear()
        for fbo, _, _ in self._glu_bos.values():
            fbo.close()
        self._glu_bos.clear()
        for _, _, _, bo in self._lm_head_chunks:
            bo.close()
        self._lm_head_chunks.clear()
        for bo in self._scratch_bos.values():
            bo.close()
        self._scratch_bos.clear()
        if getattr(self, "_w_mm", None):
            self._w_mm.close()
            self._w_mm = None
        if getattr(self, "_w_file", None):
            self._w_file.close()
            self._w_file = None
        for attr in ("_emb_q", "_emb_s"):
            mm = getattr(self, attr, None)
            if mm is not None:
                if getattr(mm, "_mmap", None) is not None:
                    try:
                        mm._mmap.close()
                    except Exception:
                        pass
                setattr(self, attr, None)
