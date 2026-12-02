"""Python ctypes driver for xdna2_deli_npu.dll (AMD Ryzen AI XDNA2 Deli-Sliced NPU Engine)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np
import torch


def configure_low_cpu_host(threads: int = 1) -> None:
    """Disable PyTorch/OpenMP multi-core spin-waiting for non-mechinterp pure NPU+RAM execution.

    In deli-sliced mechinterp mode, PyTorch defaults to all physical CPU cores (e.g., 8 threads)
    which spin-wait between NPU dispatches. Locking host glue to 1 passive thread drops CPU
    utilization from ~8 active cores down to a single low-utilization control thread.
    """
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


DEFAULT_FLM_DIR = Path(
    os.environ.get(
        "NPU_DELI_FLM_DIR",
        str(Path.home() / "flm-bin" / "extracted"),
    )
)
DEFAULT_BRIDGE_DLL = Path(
    os.environ.get(
        "NPU_DELI_BRIDGE_DLL",
        str(Path(__file__).resolve().parent.parent / "native" / "build" / "xdna2_deli_npu.dll"),
    )
)


class Xdna2U8Buffer:
    def __init__(self, backend: "Xdna2DeliBackend", nbytes: int) -> None:
        self._backend = backend
        self.nbytes = nbytes
        ptr = ctypes.c_void_p()
        self.handle = backend._dll.xdna2_alloc_u8(backend._ctx, nbytes, ctypes.byref(ptr))
        if not self.handle:
            raise RuntimeError(f"xdna2_alloc_u8 failed for {nbytes} bytes")
        self._ptr = ptr.value
        self.view = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(self._ptr))

    def copy_from(self, data: np.ndarray) -> None:
        flat = np.ascontiguousarray(data, dtype=np.uint8).ravel()
        assert flat.size <= self.nbytes
        self.view[: flat.size] = flat
        self._backend._dll.xdna2_sync_u8_to_device(self.handle)

    def close(self) -> None:
        if getattr(self, "handle", None):
            self._backend._dll.xdna2_free_u8(self.handle)
            self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Xdna2Bf16Buffer:
    def __init__(self, backend: "Xdna2DeliBackend", n_elems: int) -> None:
        self._backend = backend
        self.n_elems = n_elems
        ptr = ctypes.c_void_p()
        self.handle = backend._dll.xdna2_alloc_bf16(backend._ctx, n_elems, ctypes.byref(ptr))
        if not self.handle:
            raise RuntimeError(f"xdna2_alloc_bf16 failed for {n_elems} elems")
        self._ptr = ptr.value
        self.u16 = np.ctypeslib.as_array((ctypes.c_uint16 * n_elems).from_address(self._ptr))

    def write_tensor(self, t: torch.Tensor) -> None:
        bf = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy().ravel()
        assert bf.size <= self.n_elems
        self.u16[: bf.size] = bf
        if bf.size < self.n_elems:
            self.u16[bf.size :] = 0
        self._backend._dll.xdna2_sync_bf16_to_device(self.handle)

    def write_tensor_rows(self, t: torch.Tensor, total_elems: int) -> None:
        bf = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy().ravel()
        assert bf.size <= self.n_elems
        self.u16[: bf.size] = bf
        # Only need to sync the active buffer; unused rows >= M are ignored when reading back [:M]!
        self._backend._dll.xdna2_sync_bf16_to_device(self.handle)

    def read_tensor_rows(self, M: int, N: int) -> torch.Tensor:
        self._backend._dll.xdna2_sync_bf16_from_device(self.handle)
        n = M * N
        arr = np.array(self.u16[:n], dtype=np.uint16, copy=True)
        return torch.from_numpy(arr).view(torch.bfloat16).reshape((M, N))

    def read_tensor(self, shape: tuple[int, ...]) -> torch.Tensor:
        self._backend._dll.xdna2_sync_bf16_from_device(self.handle)
        n = int(np.prod(shape))
        arr = np.array(self.u16[:n], dtype=np.uint16, copy=True)
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)

    def close(self) -> None:
        if getattr(self, "handle", None):
            self._backend._dll.xdna2_free_bf16(self.handle)
            self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Xdna2DeliBackend:
    """Direct AMD Strix Point XDNA2 NPU execution engine using FLM's signed AIE2P xclbins."""

    def __init__(
        self,
        flm_dir: Path = DEFAULT_FLM_DIR,
        bridge_dll: Path = DEFAULT_BRIDGE_DLL,
        dequant_xclbin: Optional[Path] = None,
        mm_xclbin: Optional[Path] = None,
        lm_head_xclbin: Optional[Path] = None,
    ) -> None:
        self.flm_dir = Path(flm_dir)
        self._dll_dir_handle = os.add_dll_directory(str(self.flm_dir))
        self._dll = ctypes.CDLL(str(bridge_dll))
        self._setup_signatures()

        xdir = self.flm_dir / "xclbins"
        dq = dequant_xclbin if dequant_xclbin is not None else (xdir / "Nanbeige4.1-3B-NPU2" / "dequant.xclbin")
        mm = mm_xclbin if mm_xclbin is not None else (xdir / "Nanbeige4.1-3B-NPU2" / "mm.xclbin")
        lh = lm_head_xclbin  # optional; None skips registering lm_head.xclbin

        self._ctx = self._dll.xdna2_open(
            str(dq).encode("utf-8") if dq else b"",
            str(mm).encode("utf-8") if mm else b"",
            str(lh).encode("utf-8") if lh else b"",
        )
        if not self._ctx:
            raise RuntimeError("xdna2_open failed — check NPU availability and xclbin paths")

        # Reusable scratch BOs grown lazily to avoid per-call XRT allocation overhead
        self._scratch_w_bf16: Optional[Xdna2Bf16Buffer] = None
        self._scratch_a_bf16: Optional[Xdna2Bf16Buffer] = None
        self._scratch_c_bf16: Optional[Xdna2Bf16Buffer] = None
        self._scratch_x_vec: Optional[Xdna2Bf16Buffer] = None
        self._scratch_y_vec: Optional[Xdna2Bf16Buffer] = None

    def _setup_signatures(self) -> None:
        d = self._dll
        d.xdna2_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        d.xdna2_open.restype = ctypes.c_void_p
        d.xdna2_close.argtypes = [ctypes.c_void_p]
        d.xdna2_close.restype = None

        d.xdna2_alloc_u8.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        d.xdna2_alloc_u8.restype = ctypes.c_void_p
        d.xdna2_free_u8.argtypes = [ctypes.c_void_p]
        d.xdna2_free_u8.restype = None
        d.xdna2_sync_u8_to_device.argtypes = [ctypes.c_void_p]
        d.xdna2_sync_u8_to_device.restype = None

        d.xdna2_alloc_bf16.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        d.xdna2_alloc_bf16.restype = ctypes.c_void_p
        d.xdna2_free_bf16.argtypes = [ctypes.c_void_p]
        d.xdna2_free_bf16.restype = None
        d.xdna2_sync_bf16_to_device.argtypes = [ctypes.c_void_p]
        d.xdna2_sync_bf16_to_device.restype = None
        d.xdna2_sync_bf16_from_device.argtypes = [ctypes.c_void_p]
        d.xdna2_sync_bf16_from_device.restype = None

        d.xdna2_run_dequant_q4_1.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p
        ]
        d.xdna2_run_dequant_q4_1.restype = ctypes.c_int

        d.xdna2_run_gemm_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        d.xdna2_run_gemm_bf16.restype = ctypes.c_int

        d.xdna2_run_gemv_q4_1.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        d.xdna2_run_gemv_q4_1.restype = ctypes.c_int

        d.xdna2_run_q4_1_multi_fast.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        d.xdna2_run_q4_1_multi_fast.restype = ctypes.c_int

        d.xdna2_get_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        d.xdna2_get_stats.restype = None

    def alloc_u8(self, nbytes: int) -> Xdna2U8Buffer:
        return Xdna2U8Buffer(self, nbytes)

    def alloc_bf16(self, n_elems: int) -> Xdna2Bf16Buffer:
        return Xdna2Bf16Buffer(self, n_elems)

    def _ensure_scratch(self, attr: str, n_elems: int) -> Xdna2Bf16Buffer:
        buf = getattr(self, attr)
        if buf is None or buf.n_elems < n_elems:
            if buf is not None:
                buf.close()
            buf = self.alloc_bf16(n_elems)
            setattr(self, attr, buf)
        return buf

    def linear_multi_fast(
        self,
        x: torch.Tensor,
        projections: Sequence[Tuple[Xdna2U8Buffer, int, int]],
        K: int,
    ) -> List[torch.Tensor]:
        """Non-mechinterp fused C++ dispatch for 1+ projections sharing the same input X[M, K].

        Each item in `projections` is `(w_reordered_bo, N, act_mode)`.
        Copies and partial-syncs X[M, K] ONCE (only M*K*2 bytes), runs all dequant+mm dispatches
        back-to-back in native C++, and partial-syncs outputs directly into contiguous BF16 tensors
        with zero intermediate NumPy copies.
        """
        assert x.ndim == 2 and x.shape[1] == K
        M = x.shape[0]
        M_pad = ((M + 255) // 256) * 256
        n_proj = len(projections)
        max_N = max(p[1] for p in projections)

        w_bf16 = self._ensure_scratch("_scratch_w_bf16", max_N * K)
        a_bf16 = self._ensure_scratch("_scratch_a_bf16", M_pad * K)
        c_bf16 = self._ensure_scratch("_scratch_c_bf16", M_pad * max_N)

        x_bf = x.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        outputs = [torch.empty((M, N), dtype=torch.bfloat16) for _, N, _ in projections]

        N_arr = (ctypes.c_uint32 * n_proj)(*(N for _, N, _ in projections))
        act_arr = (ctypes.c_int * n_proj)(*(act for _, _, act in projections))
        y_ptrs = (ctypes.c_void_p * n_proj)(*(t.data_ptr() for t in outputs))
        w_bos = (ctypes.c_void_p * n_proj)(*(bo.handle for bo, _, _ in projections))

        rc = self._dll.xdna2_run_q4_1_multi_fast(
            self._ctx,
            M,
            M_pad,
            K,
            n_proj,
            N_arr,
            act_arr,
            ctypes.c_void_p(x_bf.data_ptr()),
            y_ptrs,
            w_bos,
            w_bf16.handle,
            a_bf16.handle,
            c_bf16.handle,
        )
        if rc != 0:
            raise RuntimeError(f"xdna2_run_q4_1_multi_fast failed with status {rc}")
        return outputs

    def linear_batched_q4_1(
        self,
        x: torch.Tensor,
        w_reordered_bo: Xdna2U8Buffer,
        K: int,
        N: int,
        act_mode: int = 0,
    ) -> torch.Tensor:
        """Run Y[M, N] = act(X[M, K] @ dequant(W_q4_1[N, K])^T) on AMD XDNA2 NPU."""
        return self.linear_multi_fast(x, [(w_reordered_bo, N, act_mode)], K)[0]

    def linear_gemv_q4_1(
        self,
        x: torch.Tensor,
        w_q4_1_bo: Xdna2U8Buffer,
        K: int,
        N_pad: int,
        N_out: int,
    ) -> torch.Tensor:
        """Run single-token Y[1, N_out] = X[1, K] @ W_q4_1[N_pad, K]^T directly on lm_head.xclbin."""
        assert x.numel() == K
        x_buf = self._ensure_scratch("_scratch_x_vec", K)
        y_buf = self._ensure_scratch("_scratch_y_vec", N_pad)
        x_buf.write_tensor(x.reshape(K))
        rc = self._dll.xdna2_run_gemv_q4_1(self._ctx, K, N_pad, y_buf.handle, w_q4_1_bo.handle, x_buf.handle)
        if rc != 0:
            raise RuntimeError(f"xdna2_run_gemv_q4_1 failed with status {rc}")
        return y_buf.read_tensor((1, N_pad))[:, :N_out]

    def stats(self) -> dict[str, int]:
        dq = ctypes.c_uint64()
        mm = ctypes.c_uint64()
        gv = ctypes.c_uint64()
        self._dll.xdna2_get_stats(self._ctx, ctypes.byref(dq), ctypes.byref(mm), ctypes.byref(gv))
        return {"dequant_calls": dq.value, "mm_calls": mm.value, "gemv_calls": gv.value}

    def close(self) -> None:
        for attr in ("_scratch_w_bf16", "_scratch_a_bf16", "_scratch_c_bf16", "_scratch_x_vec", "_scratch_y_vec"):
            buf = getattr(self, attr, None)
            if buf is not None:
                buf.close()
                setattr(self, attr, None)
        if getattr(self, "_ctx", None):
            self._dll.xdna2_close(self._ctx)
            self._ctx = None
        if getattr(self, "_dll_dir_handle", None):
            self._dll_dir_handle.close()
            self._dll_dir_handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
