"""Pure-Python mmap GGUF v3 reader with exact PrismML PTQ1_0/Q1_0/PQ2_0 & Hadamard support.

Decodes PrismML Bonsai 1 (Q1_0), Bonsai 2 (PTQ1_0 + Hadamard v1/v2), and
Bonsai 2.5 (PTQ1_0 + Hadamard v1 + optional Q4_0 MTP head) tensors directly
into FP32/BF16 without requiring external `gguf` or `einops` packages.
"""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# GGML tensor type IDs (upstream + PrismML extensions)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_Q1_0 = 41      # PrismML 1-bit g128 (Bonsai-8B)
GGML_TYPE_Q2_0 = 42      # group-64 2-bit
GGML_TYPE_PQ2_0 = 142    # PrismML 2-bit g128
GGML_TYPE_PTQ1_0 = 143   # PrismML ternary g128 (Bonsai 2 / 2.5)

# (block_size_elements, block_size_bytes)
GGML_TYPE_INFO: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_Q1_0: (128, 18),     # 2 B fp16 d + 16 B sign bits
    GGML_TYPE_Q2_0: (64, 18),      # 2 B fp16 d + 16 B 2-bit
    GGML_TYPE_PQ2_0: (128, 34),    # 2 B fp16 d + 32 B 2-bit
    GGML_TYPE_PTQ1_0: (128, 28),   # 24 B qs + 2 B qh + 2 B fp16 d
}

GGML_TYPE_NAMES: Dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q4_1: "Q4_1",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_BF16: "BF16",
    GGML_TYPE_Q1_0: "Q1_0",
    GGML_TYPE_Q2_0: "Q2_0",
    GGML_TYPE_PQ2_0: "PQ2_0",
    GGML_TYPE_PTQ1_0: "PTQ1_0",
}

_SCALAR_FMTS = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


@dataclass
class GGUFTensorInfo:
    name: str
    dims_gguf: Tuple[int, ...]  # GGML order: (ne0, ne1, ...)
    ggml_type: int
    offset: int                 # relative to data_offset

    @property
    def shape_row_major(self) -> Tuple[int, ...]:
        """Standard PyTorch/NumPy row-major shape (ne_{n-1}, ..., ne1, ne0)."""
        return tuple(reversed(self.dims_gguf))

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims_gguf:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        if self.ggml_type not in GGML_TYPE_INFO:
            raise ValueError(f"Unsupported GGML type {self.ggml_type} for tensor {self.name}")
        bs, bbytes = GGML_TYPE_INFO[self.ggml_type]
        n = self.n_elements
        assert n % bs == 0, f"{self.name}: n_elements {n} not divisible by block size {bs}"
        return (n // bs) * bbytes


@dataclass
class HadamardSpec:
    version: int = 0
    block_size: int = 0
    tied_output: bool = False
    gdn_v_grouped: bool = False
    sign_mode: str = "identity"
    sign_by_width: Dict[int, np.ndarray] = field(default_factory=dict)
    weight_names: set = field(default_factory=set)
    inverse_weight_names: set = field(default_factory=set)

    @property
    def enabled(self) -> bool:
        return self.version > 0

    def is_folded(self, tensor_name: str) -> bool:
        return tensor_name in self.weight_names or tensor_name in self.inverse_weight_names

    def signs_for_width(self, width: int) -> Optional[np.ndarray]:
        if self.sign_mode == "identity" or not self.sign_by_width:
            return None
        if width not in self.sign_by_width:
            raise KeyError(f"Hadamard sign vector missing for width {width}")
        return self.sign_by_width[width]


def _build_ptq1_0_lut() -> Tuple[np.ndarray, np.ndarray]:
    """Precompute byte -> 5 trits (qs) and byte -> 4 trits (qh) lookup tables.

    Matches `dequantize_row_ptq1_0` in PrismML llama.cpp (`ggml/src/ggml-quants.c`):
        uint8_t q = byte * pow3[n];
        int16_t xi = ((uint16_t) q * 3) >> 8;
        trit = xi - 1  in {-1, 0, +1}
    """
    pow3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
    b = np.arange(256, dtype=np.uint16)[:, None]
    q = (b * pow3[None, :]) & np.uint16(0xFF)
    xi = ((q * np.uint16(3)) >> np.uint16(8)).astype(np.int8) - np.int8(1)
    # lut5: (256, 5), lut4: (256, 4)
    return np.ascontiguousarray(xi), np.ascontiguousarray(xi[:, :4])


_PTQ1_0_LUT5, _PTQ1_0_LUT4 = _build_ptq1_0_lut()


def dequantize_ptq1_0(raw_bytes: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact vectorized decoder for PrismML PTQ1_0 (GGML type 143).

    Block layout (28 bytes -> 128 weights):
      - qs[0..15]  (stage c=16): 5 trits x 16 bytes -> weights 0..79   (order: nn in 0..4, m in 0..15)
      - qs[16..23] (stage c=8):  5 trits x  8 bytes -> weights 80..119 (order: nn in 0..4, m in 0..7)
      - qh[0..1]:                4 trits x  2 bytes -> weights 120..127 (order: nn in 0..3, h in 0..1)
      - d: fp16 scale at bytes 26..27
    """
    n_elems = int(np.prod(shape))
    assert n_elems % 128 == 0
    nb = n_elems // 128
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 28)

    d = blocks[:, 26:28].copy().view(np.float16).astype(np.float32)  # (nb, 1)

    out_i8 = np.empty((nb, 128), dtype=np.int8)
    # Stage c=16: qs[:, 0:16] -> lut5 -> (nb, 16, 5) -> transpose(0, 2, 1) -> (nb, 80)
    t16 = _PTQ1_0_LUT5[blocks[:, 0:16]]
    out_i8[:, 0:80] = t16.transpose(0, 2, 1).reshape(nb, 80)

    # Stage c=8: qs[:, 16:24] -> lut5 -> (nb, 8, 5) -> transpose(0, 2, 1) -> (nb, 40)
    t8 = _PTQ1_0_LUT5[blocks[:, 16:24]]
    out_i8[:, 80:120] = t8.transpose(0, 2, 1).reshape(nb, 40)

    # qh[:, 0:2] -> lut4 -> (nb, 2, 4) -> transpose(0, 2, 1) -> (nb, 8)
    th = _PTQ1_0_LUT4[blocks[:, 24:26]]
    out_i8[:, 120:128] = th.transpose(0, 2, 1).reshape(nb, 8)

    out = out_i8.astype(np.float32) * d
    return out.reshape(shape)


def dequantize_q1_0(raw_bytes: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact vectorized decoder for PrismML Q1_0 (GGML type 41, 1-bit g128)."""
    n_elems = int(np.prod(shape))
    assert n_elems % 128 == 0
    nb = n_elems // 128
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 18)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
    bits = np.unpackbits(blocks[:, 2:18], axis=1, bitorder="little")  # (nb, 128) in {0, 1}
    signs = (bits.astype(np.float32) * 2.0) - 1.0  # 1 -> +1, 0 -> -1
    return (signs * d).reshape(shape)


def dequantize_pq2_0(raw_bytes: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact vectorized decoder for PrismML PQ2_0 (GGML type 142, 2-bit g128)."""
    n_elems = int(np.prod(shape))
    assert n_elems % 128 == 0
    nb = n_elems // 128
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 34)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:34]
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :]
    q = (((qs[:, :, None] >> shifts) & np.uint8(3)).astype(np.int8) - np.int8(1)).reshape(nb, 128)
    return (q.astype(np.float32) * d).reshape(shape)


def dequantize_q4_0(raw_bytes: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact vectorized decoder for GGML Q4_0 (type 2)."""
    n_elems = int(np.prod(shape))
    assert n_elems % 32 == 0
    nb = n_elems // 32
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 18)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:18]
    lo = (qs & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
    hi = (qs >> np.uint8(4)).astype(np.int8) - np.int8(8)
    q = np.concatenate([lo, hi], axis=1).astype(np.float32)
    return (q * d).reshape(shape)


def dequantize_q4_1(raw_bytes: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact vectorized decoder for GGML Q4_1 (type 3)."""
    n_elems = int(np.prod(shape))
    assert n_elems % 32 == 0
    nb = n_elems // 32
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 20)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    m = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 4:20]
    lo = (qs & np.uint8(0x0F)).astype(np.float32)
    hi = (qs >> np.uint8(4)).astype(np.float32)
    q = np.concatenate([lo, hi], axis=1)
    return (q * d + m).reshape(shape)


def dequantize_q8_0(raw_bytes: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact vectorized decoder for GGML Q8_0 (type 8)."""
    n_elems = int(np.prod(shape))
    assert n_elems % 32 == 0
    nb = n_elems // 32
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 34)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:34].view(np.int8).astype(np.float32)
    return (q * d).reshape(shape)


def dequantize_bf16(raw_bytes: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact decoder for GGML BF16 (type 30) -> FP32."""
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16).copy()
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


_HADAMARD_CACHE: Dict[int, torch.Tensor] = {}


def _get_sylvester_matrix(n: int) -> torch.Tensor:
    """Cached normalized Sylvester Walsh-Hadamard matrix H_n of shape (n, n)."""
    mat = _HADAMARD_CACHE.get(n)
    if mat is None:
        idx = np.arange(n, dtype=np.uint32)
        pop = np.bitwise_count(idx[:, None] & idx[None, :]) & 1
        h = np.where(pop, -1.0, 1.0).astype(np.float32) / (n ** 0.5)
        mat = torch.from_numpy(h).contiguous()
        _HADAMARD_CACHE[n] = mat
    return mat


def fwht_blocks_torch(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard transform along the last dimension in blocks.

    Uses Kronecker factorization H_{A*B} = H_A (x) H_B with BLAS GEMM:
      - block_size <= 64: single matmul with H_B
      - block_size > 64: split block_size = A * B (e.g. 512=16*32, 1024=32*32, 4096=64*64)
        and compute H_A @ V @ H_B via two tiny L1-cache-resident BLAS matmuls (~15-20x faster).
    """
    orig_shape = x.shape
    k = orig_shape[-1]
    assert k % block_size == 0, f"Last dim {k} not divisible by Hadamard block_size {block_size}"
    assert (block_size & (block_size - 1)) == 0 and block_size > 0

    y = x.to(torch.float32)
    if block_size <= 64:
        h = _get_sylvester_matrix(block_size)
        return (y.reshape(-1, block_size) @ h).reshape(orig_shape)

    # Factor block_size = a * b (both powers of 2, balanced near sqrt(block_size))
    bits = block_size.bit_length() - 1
    a = 1 << (bits // 2)
    b = 1 << (bits - bits // 2)
    ha = _get_sylvester_matrix(a)
    hb = _get_sylvester_matrix(b)

    # For V of shape (N, a, b): vec(H_a V H_b^T) = (H_a (x) H_b) vec(V), and H_b^T = H_b.
    v = y.reshape(-1, a, b)
    # 1. Right-multiply by H_b: (N*a, b) @ (b, b) -> (N, a, b)
    v = (v.reshape(-1, b) @ hb).reshape(-1, a, b)
    # 2. Left-multiply by H_a: (N, b, a) @ (a, a) -> (N, b, a) -> transpose -> (N, a, b)
    v = (v.transpose(1, 2).reshape(-1, a) @ ha).reshape(-1, b, a).transpose(1, 2).contiguous()
    return v.reshape(orig_shape)


def unrotate_prism_hadamard(
    w_folded: torch.Tensor,
    block_size: int,
    signs: Optional[np.ndarray],
    row_chunk: int = 4096,
) -> torch.Tensor:
    """Un-rotate a PrismML Hadamard-folded weight tensor back to primal basis.

    Both folded matmul weights (W_f = W * D * H -> W = (W_f * H) * D) and
    latent lookup embeddings (z = H * (D * e) -> e = D * (H * z)) invert via
    the exact same operation along the last dimension:
        W_primal = FWHT_block(W_f) * signs

    Processes rows in chunks to keep peak RAM tiny even on 248320 x 5120 embeddings.
    """
    assert w_folded.ndim == 2
    rows, cols = w_folded.shape
    signs_t = torch.from_numpy(signs.astype(np.float32)) if signs is not None else None
    out = torch.empty((rows, cols), dtype=torch.float32)
    for r0 in range(0, rows, row_chunk):
        r1 = min(r0 + row_chunk, rows)
        chunk = fwht_blocks_torch(w_folded[r0:r1], block_size)
        if signs_t is not None:
            chunk.mul_(signs_t)
        out[r0:r1] = chunk
    return out


class BonsaiGGUFReader:
    """Memory-mapped GGUF v3 reader tailored for Bonsai 1 / 2 / 2.5 models."""

    def __init__(self, path: str):
        self.path = path
        self._fp = open(path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: Dict[str, Any] = {}
        self.tensors: Dict[str, GGUFTensorInfo] = {}
        self.data_offset: int = 0
        self.hadamard: HadamardSpec = HadamardSpec()
        self._parse()

    def close(self):
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "BonsaiGGUFReader":
        return self

    def __exit__(self, *exc):
        self.close()

    def _read_u64(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_u32(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_str(self, pos: int) -> Tuple[str, int]:
        n, pos = self._read_u64(pos)
        s = self._mm[pos : pos + n].decode("utf-8", errors="replace")
        return s, pos + n

    def _read_val(self, pos: int, vtype: int, keep_large: bool = False) -> Tuple[Any, int]:
        if vtype in _SCALAR_FMTS:
            fmt, sz = _SCALAR_FMTS[vtype]
            return struct.unpack_from(fmt, self._mm, pos)[0], pos + sz
        if vtype == 8:
            return self._read_str(pos)
        if vtype == 9:
            etype, cnt = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            if etype in _SCALAR_FMTS:
                fmt, sz = _SCALAR_FMTS[etype]
                byte_len = cnt * sz
                if keep_large or cnt <= 65536:
                    np_dtype = {
                        0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16,
                        4: np.uint32, 5: np.int32, 6: np.float32, 7: np.bool_,
                        10: np.uint64, 11: np.int64, 12: np.float64,
                    }[etype]
                    arr = np.frombuffer(self._mm, dtype=np_dtype, count=cnt, offset=pos).copy()
                    return arr, pos + byte_len
                return f"<skipped array[{cnt}]>", pos + byte_len
            elif etype == 8:
                if keep_large or cnt <= 4096:
                    vals = []
                    for _ in range(cnt):
                        s, pos = self._read_str(pos)
                        vals.append(s)
                    return vals, pos
                else:
                    # Skip large string arrays (e.g. 248k tokens/merges) unless requested
                    for _ in range(cnt):
                        n, pos = self._read_u64(pos)
                        pos += n
                    return f"<skipped str_array[{cnt}]>", pos
            else:
                vals = []
                for _ in range(cnt):
                    v, pos = self._read_val(pos, etype, keep_large=keep_large)
                    vals.append(v)
                return vals, pos
        raise ValueError(f"Unknown GGUF value type {vtype}")

    def _parse(self):
        magic = self._mm[0:4]
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {self.path}")
        ver, n_tensors, n_kv = struct.unpack_from("<IQQ", self._mm, 4)
        pos = 24

        keep_keys = {
            "prism.hadamard.sign_values",
            "prism.hadamard.sign_widths",
            "prism.hadamard.weight_names",
            "prism.hadamard.inverse_weight_names",
            "tokenizer.chat_template",
        }
        for _ in range(n_kv):
            k, pos = self._read_str(pos)
            vt, pos = self._read_u32(pos)
            v, pos = self._read_val(pos, vt, keep_large=(k in keep_keys))
            self.kv[k] = v

        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            nd, pos = self._read_u32(pos)
            dims = struct.unpack_from("<" + "Q" * nd, self._mm, pos)
            pos += 8 * nd
            ggml_type, offset = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            self.tensors[name] = GGUFTensorInfo(
                name=name, dims_gguf=dims, ggml_type=ggml_type, offset=offset
            )

        alignment = int(self.kv.get("general.alignment", 32))
        self.data_offset = (pos + alignment - 1) // alignment * alignment
        self._parse_hadamard()

    def _parse_hadamard(self):
        ver = int(self.kv.get("prism.hadamard.version", 0))
        if ver == 0:
            return
        if ver not in (1, 2):
            raise ValueError(f"Unsupported prism.hadamard.version={ver}")
        spec = HadamardSpec(
            version=ver,
            block_size=int(self.kv["prism.hadamard.block_size"]),
            tied_output=bool(self.kv.get("prism.hadamard.tied_output", False)),
            gdn_v_grouped=bool(self.kv.get("prism.hadamard.gdn_v_grouped", False)),
            sign_mode=str(self.kv.get("prism.hadamard.sign_mode", "identity")),
            weight_names=set(self.kv.get("prism.hadamard.weight_names", [])),
            inverse_weight_names=set(self.kv.get("prism.hadamard.inverse_weight_names", [])),
        )
        if spec.sign_mode == "explicit":
            widths = list(self.kv["prism.hadamard.sign_widths"])
            values = np.asarray(self.kv["prism.hadamard.sign_values"], dtype=np.int32)
            off = 0
            for w in widths:
                w = int(w)
                spec.sign_by_width[w] = values[off : off + w].astype(np.float32)
                off += w
            assert off == len(values), "prism.hadamard.sign_values length mismatch"
        self.hadamard = spec

    def raw_tensor_bytes(self, name: str) -> memoryview:
        info = self.tensors[name]
        start = self.data_offset + info.offset
        end = start + info.n_bytes
        return memoryview(self._mm)[start:end]

    def read_tensor_fp32(self, name: str, unrotate: bool = True) -> torch.Tensor:
        """Decode tensor `name` to FP32 and (if folded & unrotate=True) invert Hadamard."""
        info = self.tensors[name]
        shape = info.shape_row_major
        raw = self.raw_tensor_bytes(name)
        t = info.ggml_type

        if t == GGML_TYPE_F32:
            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        elif t == GGML_TYPE_F16:
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif t == GGML_TYPE_BF16:
            arr = dequantize_bf16(raw, shape)
        elif t == GGML_TYPE_Q4_0:
            arr = dequantize_q4_0(raw, shape)
        elif t == GGML_TYPE_Q4_1:
            arr = dequantize_q4_1(raw, shape)
        elif t == GGML_TYPE_Q8_0:
            arr = dequantize_q8_0(raw, shape)
        elif t == GGML_TYPE_Q1_0:
            arr = dequantize_q1_0(raw, shape)
        elif t == GGML_TYPE_PQ2_0:
            arr = dequantize_pq2_0(raw, shape)
        elif t == GGML_TYPE_PTQ1_0:
            arr = dequantize_ptq1_0(raw, shape)
        else:
            raise ValueError(f"Unsupported GGML tensor type {t} on {name}")

        tensor = torch.from_numpy(arr)
        if unrotate and self.hadamard.enabled and self.hadamard.is_folded(name):
            width = tensor.shape[-1]
            signs = self.hadamard.signs_for_width(width)
            tensor = unrotate_prism_hadamard(tensor, self.hadamard.block_size, signs)
        return tensor
