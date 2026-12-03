"""Zero-copy mmap GGUF v3 reader & exact dequantizers for Inkling-2-Mini (inkling2_loop).

Supports all GGML tensor types present in Inkling-2-Mini GGUFs (including Unsloth Dynamic 3.1):
  - F32   (type 0)
  - F16   (type 1)
  - Q8_0  (type 8)
  - Q4_K  (type 12)
  - Q5_K  (type 13)
  - Q6_K  (type 14)
  - BF16  (type 30)
  - MXFP4 (type 39)
  - NVFP4 (type 40)

Supports single-expert slicing on 3D MoE tensors ([K, N, n_experts] in GGML column-major order)
without materializing all 128 experts in host RAM.
"""
from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


# GGML type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39
GGML_TYPE_NVFP4 = 40

# (block_elements, block_bytes)
GGML_BLOCK_INFO: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_MXFP4: (32, 17),
    GGML_TYPE_NVFP4: (64, 36),
}

# Exact GGML kvalues_mxfp4 (= 2 * E2M1_float)
_KVALUES_FP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32
)


def _build_ue4m3_lut() -> np.ndarray:
    """Exact ggml_ue4m3_to_fp32 lookup table (includes * 0.5 factor matching _KVALUES_FP4)."""
    lut = np.zeros(256, dtype=np.float32)
    for x in range(256):
        if x == 0 or x == 0x7F:
            lut[x] = 0.0
            continue
        exp = (x >> 3) & 0xF
        man = x & 0x7
        if exp == 0:
            raw = np.ldexp(float(man), -9)
        else:
            raw = np.ldexp(1.0 + float(man) / 8.0, exp - 7)
        lut[x] = np.float32(raw * 0.5)
    return lut


def _build_e8m0_half_lut() -> np.ndarray:
    """Exact ggml_e8m0_to_fp32_half lookup table for MXFP4."""
    lut = np.zeros(256, dtype=np.float32)
    for x in range(256):
        if x < 2:
            bits = 0x00200000 << x
            lut[x] = np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]
        else:
            bits = (x - 1) << 23
            lut[x] = np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]
    return lut


_UE4M3_LUT = _build_ue4m3_lut()
_E8M0_HALF_LUT = _build_e8m0_half_lut()


@dataclass
class GGUFTensorMeta:
    name: str
    dims_gguf: Tuple[int, ...]  # GGML order: [ne0 (contiguous), ne1, ne2, ...]
    ggml_type: int
    offset: int  # relative to tensor data section start

    @property
    def shape_torch(self) -> Tuple[int, ...]:
        """PyTorch row-major shape (reversed GGML dims)."""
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
    """Unpack 8 6-bit scales & mins from 12-byte K-quant scale field [..., 12]."""
    sc = np.empty(scales.shape[:-1] + (8,), dtype=np.uint8)
    mn = np.empty(scales.shape[:-1] + (8,), dtype=np.uint8)
    sc[..., 0:4] = scales[..., 0:4] & 63
    mn[..., 0:4] = scales[..., 4:8] & 63
    sc[..., 4:8] = (scales[..., 8:12] & 0x0F) | ((scales[..., 0:4] >> 6) << 4)
    mn[..., 4:8] = (scales[..., 8:12] >> 4) | ((scales[..., 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def dequantize_bytes(raw: np.ndarray, ggml_type: int, shape: Tuple[int, ...]) -> np.ndarray:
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
        d = b[:, :2].view(np.float16).astype(np.float32)  # [nb, 1]
        qs = b[:, 2:].view(np.int8).astype(np.float32)    # [nb, 32]
        return (qs * d).reshape(shape)

    if ggml_type == GGML_TYPE_NVFP4:
        nb = numel // 64
        b = raw.reshape(nb, 36)
        d = _UE4M3_LUT[b[:, :4]]  # [nb, 4]
        qs = b[:, 4:].reshape(nb, 4, 8)  # 4 sub-blocks x 8 bytes (16 nibbles)
        lo = _KVALUES_FP4[qs & 0x0F]     # [nb, 4, 8] -> indices 0..7
        hi = _KVALUES_FP4[qs >> 4]       # [nb, 4, 8] -> indices 8..15
        vals = np.concatenate([lo, hi], axis=2)  # [nb, 4, 16]
        out = vals * d[:, :, None]
        return out.reshape(shape)

    if ggml_type == GGML_TYPE_MXFP4:
        nb = numel // 32
        b = raw.reshape(nb, 17)
        d = _E8M0_HALF_LUT[b[:, 0]][:, None]  # [nb, 1]
        qs = b[:, 1:]                          # [nb, 16]
        lo = _KVALUES_FP4[qs & 0x0F]           # [nb, 16]
        hi = _KVALUES_FP4[qs >> 4]             # [nb, 16]
        out = np.concatenate([lo, hi], axis=1) * d
        return out.reshape(shape)

    if ggml_type == GGML_TYPE_Q4_K:
        nb = numel // 256
        b = raw.reshape(nb, 144)
        d = b[:, 0:2].view(np.float16).astype(np.float32)      # [nb, 1]
        dmin = b[:, 2:4].view(np.float16).astype(np.float32)   # [nb, 1]
        sc, mn = _get_scale_min_k4(b[:, 4:16])                 # [nb, 8]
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
        d = b[:, 0:2].view(np.float16).astype(np.float32)      # [nb, 1]
        dmin = b[:, 2:4].view(np.float16).astype(np.float32)   # [nb, 1]
        sc, mn = _get_scale_min_k4(b[:, 4:16])                 # [nb, 8]
        qh = b[:, 16:48]                                       # [nb, 32]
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
        d = b[:, 208:210].view(np.float16).astype(np.float32)  # [nb, 1]
        out = np.empty((nb, 2, 128), dtype=np.float32)
        for half in range(2):
            ql_h = ql[:, half, :]  # [nb, 64]
            qh_h = qh[:, half, :]  # [nb, 32]
            sc_h = sc[:, half, :]  # [nb, 8]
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


class InklingGGUF:
    """Zero-copy memory-mapped GGUF v3 reader tailored for Inkling-2-Mini."""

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
        self.vocab_merges: Optional[List[str]] = None
        self.data_offset: int = 0
        self._parse_header(load_vocab=load_vocab)

    def _parse_header(self, load_vocab: bool) -> None:
        f = self._file
        f.seek(0)
        magic = f.read(4)
        if magic != b"GGUF":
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
                keep_arr = load_vocab and key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges")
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
            elif k == "tokenizer.ggml.merges":
                self.vocab_merges = v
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

    def has_tensor(self, name: str) -> bool:
        return name in self.tensors

    def read_tensor_raw(self, name: str) -> Tuple[np.ndarray, int, int, int]:
        """Zero-copy raw GGML bytes for a 2D tensor [N, K] -> (raw_u8, ggml_type, N, K)."""
        meta = self.tensors[name]
        assert len(meta.dims_gguf) == 2
        K, N = meta.dims_gguf
        start = self.data_offset + meta.offset
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=meta.nbytes, offset=start)
        return raw, meta.ggml_type, N, K

    def read_expert_raw(self, name: str, expert_idx: int) -> Tuple[np.ndarray, int, int, int, float]:
        """Zero-copy raw GGML bytes + companion scale for a single MoE expert slice [N, K]."""
        meta = self.tensors[name]
        assert len(meta.dims_gguf) == 3, f"Expected 3D MoE tensor, got {meta.dims_gguf}"
        K, N, n_exp = meta.dims_gguf
        assert 0 <= expert_idx < n_exp
        qk, bs = GGML_BLOCK_INFO[meta.ggml_type]
        exp_bytes = ((K * N) // qk) * bs
        start = self.data_offset + meta.offset + expert_idx * exp_bytes
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=exp_bytes, offset=start)
        s_val = 1.0
        scale_name = name[:-7] + ".scale" if name.endswith(".weight") else name + ".scale"
        if scale_name in self.tensors:
            s_meta = self.tensors[scale_name]
            s_off = self.data_offset + s_meta.offset + expert_idx * 4
            s_val = struct.unpack("<f", self._mm[s_off : s_off + 4])[0]
        return raw, meta.ggml_type, N, K, s_val

    def read_tensor_fp32(self, name: str) -> torch.Tensor:
        """Read and dequantize a full tensor into FP32 torch.Tensor (PyTorch row-major shape)."""
        meta = self.tensors[name]
        start = self.data_offset + meta.offset
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=meta.nbytes, offset=start)
        arr = dequantize_bytes(raw, meta.ggml_type, meta.shape_torch)
        return torch.from_numpy(arr)

    def read_rows_fp32(self, name: str, row_indices: List[int]) -> torch.Tensor:
        """Fast row-indexed lookup on 2D tensor [N, K] (e.g., token_embd.weight) without full dequant."""
        meta = self.tensors[name]
        assert len(meta.dims_gguf) == 2
        K, N = meta.dims_gguf
        qk, bs = GGML_BLOCK_INFO[meta.ggml_type]
        row_bytes = (K // qk) * bs
        out = np.empty((len(row_indices), K), dtype=np.float32)
        base = self.data_offset + meta.offset
        for i, r in enumerate(row_indices):
            raw = np.frombuffer(self._mm, dtype=np.uint8, count=row_bytes, offset=base + int(r) * row_bytes)
            out[i] = dequantize_bytes(raw, meta.ggml_type, (K,))
        return torch.from_numpy(out)

    def read_row_chunk_fp32(self, name: str, row_start: int, row_count: int) -> torch.Tensor:
        """Read contiguous rows [row_start : row_start + row_count, K] from a 2D tensor [N, K]."""
        meta = self.tensors[name]
        assert len(meta.dims_gguf) == 2
        K, N = meta.dims_gguf
        qk, bs = GGML_BLOCK_INFO[meta.ggml_type]
        row_bytes = (K // qk) * bs
        base = self.data_offset + meta.offset + row_start * row_bytes
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=row_count * row_bytes, offset=base)
        arr = dequantize_bytes(raw, meta.ggml_type, (row_count, K))
        return torch.from_numpy(arr)

    def read_expert_fp32(self, name: str, expert_idx: int) -> torch.Tensor:
        """Read a single expert [N, K] slice from a 3D MoE tensor [K, N, n_experts] (GGML dims).

        Applies the companion `.scale[expert_idx]` automatically when present (NVFP4 experts).
        """
        meta = self.tensors[name]
        assert len(meta.dims_gguf) == 3, f"Expected 3D MoE tensor, got {meta.dims_gguf}"
        K, N, n_exp = meta.dims_gguf
        assert 0 <= expert_idx < n_exp
        qk, bs = GGML_BLOCK_INFO[meta.ggml_type]
        exp_bytes = ((K * N) // qk) * bs
        start = self.data_offset + meta.offset + expert_idx * exp_bytes
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=exp_bytes, offset=start)
        arr = dequantize_bytes(raw, meta.ggml_type, (N, K))
        t = torch.from_numpy(arr)

        scale_name = name[:-7] + ".scale" if name.endswith(".weight") else name + ".scale"
        if scale_name in self.tensors:
            s_meta = self.tensors[scale_name]
            s_off = self.data_offset + s_meta.offset + expert_idx * 4
            s_val = struct.unpack("<f", self._mm[s_off : s_off + 4])[0]
            t = t * s_val
        return t

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                import gc
                gc.collect()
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

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
