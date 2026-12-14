"""Direct zero-copy mmap GGUF v3 -> AMD XDNA2 NPU Weight Store for Nanbeige 4.2 / 4.3 (22xT looped).

Drop-in companion to `DeliWeightStore` that loads a local GGUF (Q4_K_M, Q5_K, Q6_K, Q8_0, F16, BF16)
directly into resident XRT Q4_K BOs for `mm_rtm2_glu.xclbin` (or Q4_1 fallback for `dequant+mm`),
supporting fused QKV BOs, native on-NPU SwiGLU (`act_mode=3`), streaming BF16 `lm_head` top-k,
and exact GGUF CPU reference verification with zero disk duplication.
"""
from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from npu_deli.q4_1 import pack_q4_1_nx, reorder_q4_1_for_dequant
from npu_deli.xdna2_backend import Xdna2DeliBackend, Xdna2U8Buffer


GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

GGML_BLOCK_INFO: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_BF16: (1, 2),
}


@dataclass
class GGUFTensorMeta:
    name: str
    dims_gguf: Tuple[int, ...]
    ggml_type: int
    offset: int

    @property
    def shape_torch(self) -> Tuple[int, ...]:
        return tuple(reversed(self.dims_gguf))

    @property
    def numel(self) -> int:
        n = 1
        for d in self.dims_gguf:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        qk, bs = GGML_BLOCK_INFO[self.ggml_type]
        return (self.numel // qk) * bs


def _get_scale_min_k4(scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.empty(scales.shape[:-1] + (8,), dtype=np.uint8)
    mn = np.empty(scales.shape[:-1] + (8,), dtype=np.uint8)
    sc[..., 0:4] = scales[..., 0:4] & 63
    mn[..., 0:4] = scales[..., 4:8] & 63
    sc[..., 4:8] = (scales[..., 8:12] & 0x0F) | ((scales[..., 0:4] >> 6) << 4)
    mn[..., 4:8] = (scales[..., 8:12] >> 4) | ((scales[..., 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def dequantize_ggml_bytes(raw: np.ndarray, ggml_type: int, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize a contiguous GGML byte slice into FP32 ndarray with the given row-major shape."""
    numel = int(np.prod(shape))
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype=np.float32, count=numel).copy().reshape(shape)
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype=np.float16, count=numel).astype(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16, count=numel).astype(np.uint32) << 16
        return u16.view(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_Q8_0:
        nb = numel // 32
        b = raw.reshape(nb, 34)
        d = b[:, :2].view(np.float16).astype(np.float32)
        qs = b[:, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(shape)
    if ggml_type == GGML_TYPE_Q4_K:
        nb = numel // 256
        b = raw.reshape(nb, 144)
        d = b[:, 0:2].view(np.float16).astype(np.float32)
        dmin = b[:, 2:4].view(np.float16).astype(np.float32)
        sc, mn = _get_scale_min_k4(b[:, 4:16])
        qs = b[:, 16:144].reshape(nb, 4, 32)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for j in range(4):
            q_lo = (qs[:, j, :] & 0x0F).astype(np.float32)
            q_hi = (qs[:, j, :] >> 4).astype(np.float32)
            out[:, 2 * j, :] = d * sc[:, 2 * j : 2 * j + 1] * q_lo - dmin * mn[:, 2 * j : 2 * j + 1]
            out[:, 2 * j + 1, :] = d * sc[:, 2 * j + 1 : 2 * j + 2] * q_hi - dmin * mn[:, 2 * j + 1 : 2 * j + 2]
        return out.reshape(shape)
    if ggml_type == GGML_TYPE_Q5_K:
        nb = numel // 256
        b = raw.reshape(nb, 176)
        d = b[:, 0:2].view(np.float16).astype(np.float32)
        dmin = b[:, 2:4].view(np.float16).astype(np.float32)
        sc, mn = _get_scale_min_k4(b[:, 4:16])
        qh = b[:, 16:48]
        qs = b[:, 48:176].reshape(nb, 4, 32)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for j in range(4):
            u1 = 1 << (2 * j)
            u2 = 1 << (2 * j + 1)
            q_lo = ((qs[:, j, :] & 0x0F) + np.where((qh & u1) != 0, 16, 0)).astype(np.float32)
            q_hi = ((qs[:, j, :] >> 4) + np.where((qh & u2) != 0, 16, 0)).astype(np.float32)
            out[:, 2 * j, :] = d * sc[:, 2 * j : 2 * j + 1] * q_lo - dmin * mn[:, 2 * j : 2 * j + 1]
            out[:, 2 * j + 1, :] = d * sc[:, 2 * j + 1 : 2 * j + 2] * q_hi - dmin * mn[:, 2 * j + 1 : 2 * j + 2]
        return out.reshape(shape)
    if ggml_type == GGML_TYPE_Q6_K:
        nb = numel // 256
        b = raw.reshape(nb, 210)
        ql = b[:, 0:128].reshape(nb, 2, 64)
        qh = b[:, 128:192].reshape(nb, 2, 32)
        sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        d = b[:, 208:210].view(np.float16).astype(np.float32)
        out = np.empty((nb, 2, 128), dtype=np.float32)
        for half in range(2):
            ql_h = ql[:, half, :]
            qh_h = qh[:, half, :]
            sc_h = sc[:, half, :]
            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
            s0 = np.repeat(sc_h[:, 0:2], 16, axis=1)
            s1 = np.repeat(sc_h[:, 2:4], 16, axis=1)
            s2 = np.repeat(sc_h[:, 4:6], 16, axis=1)
            s3 = np.repeat(sc_h[:, 6:8], 16, axis=1)
            out[:, half, 0:32] = d * s0 * q1
            out[:, half, 32:64] = d * s1 * q2
            out[:, half, 64:96] = d * s2 * q3
            out[:, half, 96:128] = d * s3 * q4
        return out.reshape(shape)
    raise NotImplementedError(f"Unsupported GGML tensor type: {ggml_type}")


class MmapGGUF:
    """Minimal zero-copy memory-mapped GGUF v2/v3 reader."""

    _TYPE_FMT = {
        0: "<B",
        1: "<b",
        2: "<H",
        3: "<h",
        4: "<I",
        5: "<i",
        6: "<f",
        7: "<?",
        10: "<Q",
        11: "<q",
        12: "<d",
    }

    def __init__(self, path: Path, load_vocab: bool = False) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: Dict[str, Any] = {}
        self.tensors: Dict[str, GGUFTensorMeta] = {}
        self.vocab_tokens: Optional[List[str]] = None
        self.data_offset: int = 0
        self._parse_header(load_vocab=load_vocab)

    def _parse_header(self, load_vocab: bool) -> None:
        f = self._file
        f.seek(0)
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {self.path}")
        ver = struct.unpack("<I", f.read(4))[0]
        if ver < 2:
            raise ValueError(f"Unsupported GGUF version: {ver}")
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def read_val(t: int, key: str = "") -> Any:
            if t == 8:
                return read_str()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                keep_arr = load_vocab and key == "tokenizer.ggml.tokens"
                if cnt > 64 and not keep_arr:
                    if et == 8:
                        for _ in range(cnt):
                            n = struct.unpack("<Q", f.read(8))[0]
                            f.seek(n, 1)
                    else:
                        f.seek(cnt * struct.calcsize(self._TYPE_FMT[et]), 1)
                    return None
                if et == 8:
                    return [read_str() for _ in range(cnt)]
                fmt = self._TYPE_FMT[et]
                sz = struct.calcsize(fmt)
                raw = f.read(cnt * sz)
                return list(struct.unpack("<" + fmt[1:] * cnt, raw))
            fmt = self._TYPE_FMT[t]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        for _ in range(n_kv):
            k = read_str()
            t = struct.unpack("<I", f.read(4))[0]
            v = read_val(t, k)
            if k == "tokenizer.ggml.tokens":
                self.vocab_tokens = v
            elif v is not None:
                self.kv[k] = v

        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = tuple(struct.unpack("<Q", f.read(8))[0] for _ in range(nd))
            gt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            self.tensors[name] = GGUFTensorMeta(name=name, dims_gguf=dims, ggml_type=gt, offset=off)

        alignment = int(self.kv.get("general.alignment", 32))
        pos = f.tell()
        self.data_offset = ((pos + alignment - 1) // alignment) * alignment

    def read_tensor_raw(self, name: str) -> Tuple[np.ndarray, int, int, int]:
        meta = self.tensors[name]
        assert len(meta.dims_gguf) == 2
        K, N = meta.dims_gguf
        start = self.data_offset + meta.offset
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=meta.nbytes, offset=start)
        return raw, meta.ggml_type, N, K

    def read_row_chunk_raw(self, name: str, row_start: int, row_count: int) -> Tuple[np.ndarray, int, int]:
        meta = self.tensors[name]
        assert len(meta.dims_gguf) == 2
        K, _ = meta.dims_gguf
        qk, bs = GGML_BLOCK_INFO[meta.ggml_type]
        row_bytes = (K // qk) * bs
        base = self.data_offset + meta.offset + row_start * row_bytes
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=row_count * row_bytes, offset=base)
        return raw, meta.ggml_type, K

    def read_tensor_fp32(self, name: str) -> torch.Tensor:
        meta = self.tensors[name]
        start = self.data_offset + meta.offset
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=meta.nbytes, offset=start)
        return torch.from_numpy(dequantize_ggml_bytes(raw, meta.ggml_type, meta.shape_torch))

    def read_rows_fp32(self, name: str, row_indices: List[int]) -> torch.Tensor:
        meta = self.tensors[name]
        assert len(meta.dims_gguf) == 2
        K, _ = meta.dims_gguf
        qk, bs = GGML_BLOCK_INFO[meta.ggml_type]
        row_bytes = (K // qk) * bs
        out = np.empty((len(row_indices), K), dtype=np.float32)
        base = self.data_offset + meta.offset
        for i, r in enumerate(row_indices):
            raw = np.frombuffer(self._mm, dtype=np.uint8, count=row_bytes, offset=base + int(r) * row_bytes)
            out[i] = dequantize_ggml_bytes(raw, meta.ggml_type, (K,))
        return torch.from_numpy(out)

    def read_row_chunk_fp32(self, name: str, row_start: int, row_count: int) -> torch.Tensor:
        raw, gtype, K = self.read_row_chunk_raw(name, row_start, row_count)
        return torch.from_numpy(dequantize_ggml_bytes(raw, gtype, (row_count, K)))

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if getattr(self, "_file", None) is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None


def _gguf_to_hf_nanbeige_name(gguf_name: str) -> str:
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if gguf_name == "output.weight":
        return "lm_head.weight"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight"
    if gguf_name.startswith("blk."):
        parts = gguf_name.split(".")
        idx = parts[1]
        tail = ".".join(parts[2:])
        mapping = {
            "attn_norm.weight": f"model.layers.{idx}.input_layernorm.weight",
            "ffn_norm.weight": f"model.layers.{idx}.post_attention_layernorm.weight",
            "attn_q_norm.weight": f"model.layers.{idx}.self_attn.q_norm.weight",
            "attn_k_norm.weight": f"model.layers.{idx}.self_attn.k_norm.weight",
            "attn_q.weight": f"model.layers.{idx}.self_attn.q_proj.weight",
            "attn_k.weight": f"model.layers.{idx}.self_attn.k_proj.weight",
            "attn_v.weight": f"model.layers.{idx}.self_attn.v_proj.weight",
            "attn_output.weight": f"model.layers.{idx}.self_attn.o_proj.weight",
            "ffn_gate.weight": f"model.layers.{idx}.mlp.gate_proj.weight",
            "ffn_up.weight": f"model.layers.{idx}.mlp.up_proj.weight",
            "ffn_down.weight": f"model.layers.{idx}.mlp.down_proj.weight",
        }
        return mapping.get(tail, gguf_name)
    return gguf_name


class NanbeigeGGUFWeightStore:
    """Drop-in `DeliWeightStore` backed directly by a local Nanbeige 4.2 / 4.3 GGUF file."""

    def __init__(
        self,
        gguf_path: Path,
        backend: Optional[Xdna2DeliBackend] = None,
        preload_npu_bos: bool = True,
        load_vocab: bool = False,
        disk_cache_dir: Optional[Path] = None,
    ) -> None:
        self.gguf_path = Path(gguf_path)
        self.model_dir = self.gguf_path.parent
        self.backend = backend
        self.disk_cache_dir = Path(disk_cache_dir) if disk_cache_dir is not None else None
        if self.disk_cache_dir is not None:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)

        self.gguf = MmapGGUF(self.gguf_path, load_vocab=load_vocab)
        kv = self.gguf.kv
        arch = str(kv.get("general.architecture", "nanbeige"))

        def _kv(suffix: str, default: Any) -> Any:
            return kv.get(f"{arch}.{suffix}", kv.get(f"llama.{suffix}", default))

        hidden = int(_kv("embedding_length", 3072))
        n_heads = int(_kv("attention.head_count", 48))
        n_kv = int(_kv("attention.head_count_kv", 8))
        head_dim = int(_kv("attention.key_length", hidden // n_heads))
        emb_meta = self.gguf.tensors["token_embd.weight"]
        vocab_size = int(_kv("vocab_size", emb_meta.shape_torch[0]))

        self.config: Dict[str, Any] = {
            "model_type": arch,
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "intermediate_size": int(_kv("feed_forward_length", 10752)),
            "num_hidden_layers": int(_kv("block_count", 22)),
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "rms_norm_eps": float(_kv("attention.layer_norm_rms_epsilon", 1e-5)),
            "rope_theta": float(_kv("rope.freq_base", 70_000_000.0)),
            "num_loops": int(_kv("num_loops", 2)),
            "skip_loop_final_norm": bool(_kv("skip_loop_final_norm", False)),
            "bos_token_id": int(kv.get("tokenizer.ggml.bos_token_id", 166100)),
            "eos_token_id": int(kv.get("tokenizer.ggml.eos_token_id", 166101)),
            "pad_token_id": int(kv.get("tokenizer.ggml.padding_token_id", 0)),
        }

        self._hf_to_gguf: Dict[str, str] = {}
        self.scalars: Dict[str, torch.Tensor] = {}
        q4_meta: Dict[str, dict] = {}
        for gname, meta in self.gguf.tensors.items():
            hname = _gguf_to_hf_nanbeige_name(gname)
            self._hf_to_gguf[hname] = gname
            if hname == "model.embed_tokens.weight":
                continue
            if len(meta.dims_gguf) == 1:
                self.scalars[hname] = self.gguf.read_tensor_fp32(gname).contiguous()
            elif len(meta.dims_gguf) == 2:
                N, K = meta.shape_torch
                q4_meta[hname] = {"shape": [N, K], "gguf_name": gname, "ggml_type": meta.ggml_type}
        self.manifest = {"q4_matrices": q4_meta, "format": "gguf_direct"}

        self._q4_bos: Dict[str, Xdna2U8Buffer] = {}
        self._q4_npad: Dict[str, int] = {}
        self._fused_bos: Dict[tuple[str, ...], tuple[Xdna2U8Buffer, int, list[tuple[int, int]]]] = {}
        self._glu_bos: Dict[tuple[str, str], tuple[Xdna2U8Buffer, int, int]] = {}
        self._lm_head_chunks: list[tuple[int, int, int, Xdna2U8Buffer]] = []
        self._use_rtm2: bool = bool(self.backend is not None and getattr(self.backend, "has_rtm2", False))

        if self.backend is not None and preload_npu_bos:
            self._preload_all_bos()

    def _pack_matrix_q4k(self, gname: str, raw: np.ndarray, gtype: int, N: int, K: int, N_pad: int, cache_key: str) -> np.ndarray:
        assert self.backend is not None
        cf = (self.disk_cache_dir / f"{cache_key}.q4k") if self.disk_cache_dir is not None else None
        if cf is not None and cf.exists():
            return np.fromfile(cf, dtype=np.uint8)
        if gtype in (GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K):
            q4k = self.backend.pack_ggml_to_q4k(raw, gtype, N, K, N_pad, K, tensor_scale=1.0)
        else:
            w = torch.from_numpy(dequantize_ggml_bytes(raw, gtype, (N, K)))
            q4k = self.backend.pack_q4k_from_fp32(w, N_pad, K)
        if cf is not None:
            q4k.tofile(cf)
        return q4k

    def _preload_all_bos(self) -> None:
        assert self.backend is not None
        for name, meta in self.manifest["q4_matrices"].items():
            if name == "lm_head.weight":
                self._preload_lm_head_chunks(chunk_rows=32768 if self._use_rtm2 else 8192)
                continue
            gname = meta["gguf_name"]
            raw, gtype, N, K = self.gguf.read_tensor_raw(gname)
            if self._use_rtm2:
                N_pad = ((N + 511) // 512) * 512
                q4k = self._pack_matrix_q4k(gname, raw, gtype, N, K, N_pad, cache_key=name.replace(".", "_"))
                bo = self.backend.alloc_u8(q4k.size)
                bo.copy_from(q4k)
                self._q4_bos[name] = bo
                self._q4_npad[name] = N_pad
            else:
                w = torch.from_numpy(dequantize_ggml_bytes(raw, gtype, (N, K)))
                blocks, _ = pack_q4_1_nx(w)
                reordered = reorder_q4_1_for_dequant(blocks, vertical_blocks=2, interleave_bytes=0)
                bo = self.backend.alloc_u8(reordered.size)
                bo.copy_from(reordered)
                self._q4_bos[name] = bo
                self._q4_npad[name] = N

    def _preload_lm_head_chunks(self, chunk_rows: int = 32768) -> None:
        assert self.backend is not None
        gname = self.manifest["q4_matrices"]["lm_head.weight"]["gguf_name"]
        N, K = self.manifest["q4_matrices"]["lm_head.weight"]["shape"]
        assert chunk_rows % 512 == 0
        self._lm_head_chunks.clear()
        for r0 in range(0, N, chunk_rows):
            r1 = min(r0 + chunk_rows, N)
            nr = r1 - r0
            raw, gtype, _ = self.gguf.read_row_chunk_raw(gname, r0, nr)
            if self._use_rtm2:
                nr_pad = ((nr + 511) // 512) * 512
                q4k = self._pack_matrix_q4k(gname, raw, gtype, nr, K, nr_pad, cache_key=f"lm_head_{r0}_{nr}")
                bo = self.backend.alloc_u8(q4k.size)
                bo.copy_from(q4k)
                self._lm_head_chunks.append((r0, nr, nr_pad, bo))
            else:
                w = torch.from_numpy(dequantize_ggml_bytes(raw, gtype, (nr, K)))
                blocks, _ = pack_q4_1_nx(w)
                reordered = reorder_q4_1_for_dequant(blocks, vertical_blocks=2, interleave_bytes=0)
                bo = self.backend.alloc_u8(reordered.size)
                bo.copy_from(reordered)
                self._lm_head_chunks.append((r0, nr, nr, bo))

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig = input_ids.shape
        flat = input_ids.detach().cpu().reshape(-1).tolist()
        rows = self.gguf.read_rows_fp32("token_embd.weight", flat)
        return rows.reshape(*orig, -1).to(torch.bfloat16)

    def dequant_matrix_cpu(self, name: str, row_start: int = 0, row_count: Optional[int] = None) -> torch.Tensor:
        meta = self.manifest["q4_matrices"][name]
        N, _ = meta["shape"]
        gname = meta["gguf_name"]
        if row_start == 0 and (row_count is None or row_count == N):
            return self.gguf.read_tensor_fp32(gname)
        rc = (N - row_start) if row_count is None else row_count
        return self.gguf.read_row_chunk_fp32(gname, row_start, rc)

    def linear(self, x: torch.Tensor, name: str, act_mode: int = 0, use_npu: bool = True) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        N, K_w = self.manifest["q4_matrices"][name]["shape"]
        assert K == K_w, f"{name}: input K={K} != weight K={K_w}"
        if use_npu and self.backend is not None:
            bo = self._q4_bos[name]
            if self._use_rtm2:
                N_pad = self._q4_npad[name]
                y2d = self.backend.linear_multi_rtm2(x2d, [(bo, N_pad, act_mode)], K)[0]
                if N_pad != N:
                    y2d = y2d[:, :N]
            else:
                y2d = self.backend.linear_batched_q4_1(x2d, bo, K, N, act_mode=act_mode)
        else:
            w = self.dequant_matrix_cpu(name).to(torch.bfloat16)
            y2d = x2d.to(torch.bfloat16).float() @ w.float().T
            if act_mode == 2:
                y2d = torch.nn.functional.silu(y2d)
            y2d = y2d.to(torch.bfloat16)
        return y2d.reshape(*orig_shape[:-1], N)

    def fuse_projections(self, groups: list[list[str]], drop_originals: bool = True) -> int:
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

    def linear_glu(self, x: torch.Tensor, gate_name: str, up_name: str, use_npu: bool = True) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.reshape(-1, K)
        key = (gate_name, up_name)
        if use_npu and self.backend is not None and key in self._glu_bos:
            fbo, N_orig, N_total = self._glu_bos[key]
            y2d = self.backend.linear_multi_rtm2(x2d, [(fbo, N_total, 3)], K)[0]
            if y2d.shape[-1] != N_orig:
                y2d = y2d[:, :N_orig]
            return y2d.reshape(*orig_shape[:-1], N_orig)
        gate, up = self.linear_multi(x, [gate_name, up_name], act_modes=[2, 0], use_npu=use_npu)
        return (gate.float() * up.float()).to(torch.bfloat16)

    def linear_multi(
        self,
        x: torch.Tensor,
        names: list[str],
        act_modes: Optional[list[int]] = None,
        use_npu: bool = True,
    ) -> list[torch.Tensor]:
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
            projs = []
            orig_Ns = []
            for name, act in zip(names, acts):
                N, K_w = self.manifest["q4_matrices"][name]["shape"]
                assert K == K_w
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

    def lm_head(self, x: torch.Tensor, use_npu: bool = True) -> torch.Tensor:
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
        for bo in getattr(self, "_scratch_bos", {}).values():
            bo.close()
        if hasattr(self, "_scratch_bos"):
            self._scratch_bos.clear()
        self.gguf.close()


class Qwen3EmbeddingGGUFWeightStore(NanbeigeGGUFWeightStore):
    """Direct zero-copy mmap GGUF v3 -> AMD XDNA2 NPU Weight Store for Qwen3-Embedding (0.6B / 4B / 8B)."""

    def __init__(
        self,
        gguf_path: Path,
        backend: Optional[Xdna2DeliBackend] = None,
        preload_npu_bos: bool = True,
        load_vocab: bool = False,
        disk_cache_dir: Optional[Path] = None,
        stream_layers: bool = False,
    ) -> None:
        self._stream_layers = bool(stream_layers)
        self._scratch_bos: Dict[int, Xdna2U8Buffer] = {}
        super().__init__(
            gguf_path,
            backend=backend,
            preload_npu_bos=preload_npu_bos and not self._stream_layers,
            load_vocab=load_vocab,
            disk_cache_dir=disk_cache_dir,
        )
        kv = self.gguf.kv
        arch = str(kv.get("general.architecture", "qwen3"))

        def _kv(suffix: str, default: Any) -> Any:
            return kv.get(f"{arch}.{suffix}", kv.get(f"qwen3.{suffix}", default))

        self.config["model_type"] = arch
        self.config["rms_norm_eps"] = float(_kv("attention.layer_norm_rms_epsilon", 1e-6))
        self.config["rope_theta"] = float(_kv("rope.freq_base", 1_000_000.0))
        self.config["eos_token_id"] = int(kv.get("tokenizer.ggml.eos_token_id", 151643))
        self.config["pad_token_id"] = int(kv.get("tokenizer.ggml.padding_token_id", 151643))

    def _get_scratch_bo(self, nbytes: int) -> Xdna2U8Buffer:
        assert self.backend is not None
        bo = self._scratch_bos.get(nbytes)
        if bo is None:
            bo = self.backend.alloc_u8(nbytes)
            self._scratch_bos[nbytes] = bo
        return bo

    def _pack_gguf_q4k(self, name: str) -> tuple[np.ndarray, int, int, int]:
        meta = self.manifest["q4_matrices"][name]
        gname = meta["gguf_name"]
        raw, gtype, N, K = self.gguf.read_tensor_raw(gname)
        N_pad = ((N + 511) // 512) * 512
        q4k = self._pack_matrix_q4k(gname, raw, gtype, N, K, N_pad, cache_key=name.replace(".", "_"))
        return q4k, N, K, N_pad

    def linear(self, x: torch.Tensor, name: str, act_mode: int = 0, use_npu: bool = True) -> torch.Tensor:
        if use_npu and self.backend is not None and self._stream_layers and name not in self._q4_bos:
            orig_shape = x.shape
            K = orig_shape[-1]
            x2d = x.reshape(-1, K)
            q4k, N, K_w, N_pad = self._pack_gguf_q4k(name)
            assert K == K_w
            bo = self._get_scratch_bo(q4k.size)
            bo.copy_from(q4k)
            y2d = self.backend.linear_multi_rtm2(x2d, [(bo, N_pad, act_mode)], K)[0]
            if N_pad != N:
                y2d = y2d[:, :N]
            return y2d.reshape(*orig_shape[:-1], N)
        return super().linear(x, name, act_mode=act_mode, use_npu=use_npu)

    def linear_glu(self, x: torch.Tensor, gate_name: str, up_name: str, use_npu: bool = True) -> torch.Tensor:
        if use_npu and self.backend is not None and self._use_rtm2 and self._stream_layers and (gate_name, up_name) not in self._glu_bos:
            orig_shape = x.shape
            K = orig_shape[-1]
            x2d = x.reshape(-1, K)
            b_g, Ng, Kg, N_pad = self._pack_gguf_q4k(gate_name)
            b_u, Nu, Ku, N_pad_u = self._pack_gguf_q4k(up_name)
            if Ng == Nu and Kg == Ku and N_pad == N_pad_u and (N_pad % 64) == 0:
                cb = Kg // 256
                g32 = b_g.reshape(N_pad // 64, cb, 2, 4736).transpose(0, 2, 1, 3).reshape(N_pad // 32, cb, 4736)
                u32 = b_u.reshape(N_pad // 64, cb, 2, 4736).transpose(0, 2, 1, 3).reshape(N_pad // 32, cb, 4736)
                inter = np.stack([u32, g32], axis=2).reshape(-1)
                fbo = self._get_scratch_bo(inter.size)
                fbo.copy_from(inter)
                y2d = self.backend.linear_multi_rtm2(x2d, [(fbo, 2 * N_pad, 3)], K)[0]
                if y2d.shape[-1] != Ng:
                    y2d = y2d[:, :Ng]
                return y2d.reshape(*orig_shape[:-1], Ng)
        return super().linear_glu(x, gate_name, up_name, use_npu=use_npu)

    def linear_multi(
        self,
        x: torch.Tensor,
        names: list[str],
        act_modes: Optional[list[int]] = None,
        use_npu: bool = True,
    ) -> list[torch.Tensor]:
        acts = act_modes if act_modes is not None else [0] * len(names)
        if (
            use_npu
            and self.backend is not None
            and self._use_rtm2
            and self._stream_layers
            and tuple(names) not in self._fused_bos
            and all(a == 0 for a in acts)
        ):
            orig_shape = x.shape
            K = orig_shape[-1]
            x2d = x.reshape(-1, K)
            parts = []
            slices: list[tuple[int, int]] = []
            total_npad = 0
            for n in names:
                q4k, N_orig, K_w, N_pad = self._pack_gguf_q4k(n)
                assert K == K_w
                parts.append(q4k)
                slices.append((N_orig, N_pad))
                total_npad += N_pad
            concat = np.concatenate(parts)
            fbo = self._get_scratch_bo(concat.size)
            fbo.copy_from(concat)
            y_cat = self.backend.linear_multi_rtm2(x2d, [(fbo, total_npad, 0)], K)[0]
            outs: list[torch.Tensor] = []
            off = 0
            for N_orig, N_pad in slices:
                outs.append(y_cat[:, off : off + N_orig].reshape(*orig_shape[:-1], N_orig))
                off += N_pad
            return outs
        return super().linear_multi(x, names, act_modes=act_modes, use_npu=use_npu)
