"""Python ctypes driver for xdna2_deli_npu.dll (AMD Ryzen AI XDNA2 Deli-Sliced NPU Engine)."""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np
import torch


def set_npu_power_mode(pmode: str = "turbo") -> bool:
    """Configure AMD XDNA2 NPU power/clock mode via xrt-smi (no-op if already set, avoids SMU transition glitch)."""
    if not pmode or os.environ.get("NPU_DELI_SKIP_PMODE") == "1":
        return False
    exe = shutil.which("xrt-smi") or r"C:\Windows\System32\AMD\xrt-smi.exe"
    if not os.path.exists(exe):
        return False
    try:
        # Check current mode first so we don't trigger redundant SMU re-clock transitions
        chk = subprocess.run(
            [exe, "examine", "-r", "platform"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if chk.returncode == 0 and f"Power Mode             : {pmode}".lower() in chk.stdout.lower():
            return True
        r = subprocess.run(
            [exe, "configure", "--pmode", pmode],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if r.returncode == 0:
            import time
            time.sleep(0.5)
            return True
        return False
    except Exception:
        return False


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

    def copy_from_partial(self, data: np.ndarray) -> None:
        flat = np.ascontiguousarray(data, dtype=np.uint8).ravel()
        assert flat.size <= self.nbytes
        self.view[: flat.size] = flat
        self._backend._dll.xdna2_sync_u8_to_device_range(self.handle, flat.size, 0)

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
        rtm2_xclbin: Optional[Path] = None,
        use_rtm2: bool = True,
        pmode: Optional[str] = "turbo",
    ) -> None:
        if pmode:
            set_npu_power_mode(pmode)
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

        # Register fused Q4_K + BFP16 8x-MAC + runtime-M (m=16..128) mm_rtm2_glu.xclbin if available (~10x faster!)
        self.has_rtm2 = False
        if use_rtm2:
            candidates = (
                [Path(rtm2_xclbin)]
                if rtm2_xclbin is not None
                else [
                    xdir / "D3-Edge-NPU2" / "mm_rtm2_glu.xclbin",
                    xdir / "MiniCPM-V-4.7-1B-NPU2" / "mm_rtm2_glu.xclbin",
                ]
            )
            for cand in candidates:
                if cand.exists():
                    rc = self._dll.xdna2_register_rtm2(self._ctx, str(cand).encode("utf-8"))
                    if rc == 0:
                        self.has_rtm2 = True
                        break

        # Pre-size rtm2 scratch BOs up to M=512 (44 MB total) so XRT never reallocates scratch BOs mid-run
        self._scratch_w_bf16: Optional[Xdna2Bf16Buffer] = None
        self._scratch_a_bf16: Optional[Xdna2Bf16Buffer] = None
        self._scratch_c_bf16: Optional[Xdna2Bf16Buffer] = None
        self._scratch_x_vec: Optional[Xdna2Bf16Buffer] = None
        self._scratch_y_vec: Optional[Xdna2Bf16Buffer] = None
        if self.has_rtm2:
            self._ensure_scratch("_scratch_a_bf16", 512 * 12288)
            self._ensure_scratch("_scratch_c_bf16", 512 * 32768)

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
        d.xdna2_sync_u8_to_device_range.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        d.xdna2_sync_u8_to_device_range.restype = None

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

        d.xdna2_register_rtm2.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        d.xdna2_register_rtm2.restype = ctypes.c_int

        d.xdna2_run_q4k_rtm2_multi.argtypes = [
            ctypes.c_void_p,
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
        ]
        d.xdna2_run_q4k_rtm2_multi.restype = ctypes.c_int

        d.xdna2_pack_q4k_from_fp32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        d.xdna2_pack_q4k_from_fp32.restype = None

        d.xdna2_pack_ggml_to_q4k.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        d.xdna2_pack_ggml_to_q4k.restype = ctypes.c_int

        d.xdna2_convert_q4_1_reordered_to_q4k.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        d.xdna2_convert_q4_1_reordered_to_q4k.restype = None

        d.xdna2_rmsnorm_f32_to_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        ]
        d.xdna2_rmsnorm_f32_to_bf16.restype = None

        d.xdna2_add_bf16_and_rmsnorm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        ]
        d.xdna2_add_bf16_and_rmsnorm.restype = None

        d.xdna2_l2norm_f32_to_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ]
        d.xdna2_l2norm_f32_to_bf16.restype = None

        d.xdna2_dory_interp_l2norm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ]
        d.xdna2_dory_interp_l2norm.restype = None

        d.xdna2_dory_silu_l2norm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ]
        d.xdna2_dory_silu_l2norm.restype = None

        d.xdna2_fused_gqa_decode.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        d.xdna2_fused_gqa_decode.restype = None

        d.xdna2_run_q4k_rtm2_lm_head_topk.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        d.xdna2_run_q4k_rtm2_lm_head_topk.restype = ctypes.c_int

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

    def pack_q4k_from_fp32(self, w_fp32: torch.Tensor, N_pad: int, K_pad: int) -> np.ndarray:
        """Fast C++ packer: FP32 [N, K] -> reordered Q4_K (4736 B/tile) for mm_rtm2_glu.xclbin."""
        w = w_fp32.detach().to(device="cpu", dtype=torch.float32).contiguous()
        N, K = w.shape
        nbytes = ((N_pad // 32) * (K_pad // 256)) * 4736
        out = np.empty(nbytes, dtype=np.uint8)
        self._dll.xdna2_pack_q4k_from_fp32(
            ctypes.c_void_p(out.ctypes.data),
            ctypes.c_void_p(w.data_ptr()),
            N,
            K,
            N_pad,
            K_pad,
        )
        return out

    def pack_ggml_to_q4k(
        self,
        raw_ggml: np.ndarray,
        ggml_type: int,
        N: int,
        K: int,
        N_pad: int,
        K_pad: int,
        tensor_scale: float = 1.0,
    ) -> np.ndarray:
        """Direct multi-threaded C++ GGML (NVFP4/Q8_0/Q5_K/Q4_K) -> reordered FLM Q4_K (4736 B/tile)."""
        src = np.ascontiguousarray(raw_ggml, dtype=np.uint8)
        nbytes = ((N_pad // 32) * (K_pad // 256)) * 4736
        out = np.empty(nbytes, dtype=np.uint8)
        rc = self._dll.xdna2_pack_ggml_to_q4k(
            ctypes.c_void_p(out.ctypes.data),
            ctypes.c_void_p(src.ctypes.data),
            int(ggml_type),
            float(tensor_scale),
            N,
            K,
            N_pad,
            K_pad,
        )
        if rc != 0:
            raise ValueError(f"xdna2_pack_ggml_to_q4k unsupported ggml_type={ggml_type} (rc={rc})")
        return out

    def convert_q4_1_reordered_to_q4k(self, q4_1_u8: np.ndarray, N: int, K: int, N_pad: int) -> np.ndarray:
        """Direct C++ tile conversion: reordered Q4_1 (5120 B/tile) -> reordered Q4_K (4736 B/tile)."""
        src = np.ascontiguousarray(q4_1_u8, dtype=np.uint8)
        nbytes = ((N_pad // 32) * (K // 256)) * 4736
        out = np.empty(nbytes, dtype=np.uint8)
        self._dll.xdna2_convert_q4_1_reordered_to_q4k(
            ctypes.c_void_p(out.ctypes.data),
            ctypes.c_void_p(src.ctypes.data),
            N,
            K,
            N_pad,
        )
        return out

    def linear_multi_rtm2(
        self,
        x: torch.Tensor,
        projections: Sequence[Tuple[Xdna2U8Buffer, int, int]],
        K: int,
    ) -> List[torch.Tensor]:
        """Fused Q4_K + BFP16 8x-MAC + runtime-M (64..512) dispatch via mm_rtm2_glu.xclbin (~10x faster!).

        Maps standard `act_mode` (0=none, 1=GeLU, 2=SiLU, 3=GLU) -> mm_rtm2_glu enum (0=none, 1=SiLU, 2=GeLU, 3=GLU).
        """
        assert self.has_rtm2, "mm_rtm2_glu.xclbin not registered"
        assert x.ndim == 2 and x.shape[1] == K
        M_total = x.shape[0]
        n_proj = len(projections)
        max_N = max(p[1] for p in projections)
        # Map (0->0, 1=GeLU->2, 2=SiLU->1, 3=GLU->3)
        act_map = {0: 0, 1: 2, 2: 1, 3: 3}
        mapped_acts = [act_map.get(act, 0) for _, _, act in projections]
        out_Ns = [(N // 2 if a == 3 else N) for (_, N, _), a in zip(projections, mapped_acts)]

        if x.dtype == torch.bfloat16 and x.device.type == "cpu" and x.is_contiguous():
            x_bf_full = x
        else:
            x_bf_full = x.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        N_arr = (ctypes.c_uint32 * n_proj)(*(N for _, N, _ in projections))
        act_arr = (ctypes.c_int * n_proj)(*mapped_acts)
        w_bos = (ctypes.c_void_p * n_proj)(*(bo.handle for bo, _, _ in projections))

        def _rtm2_covered(rows: int) -> int:
            blocks = (rows + 511) // 512
            m = 16 * ((rows + blocks * 64 - 1) // (blocks * 64))
            cov = blocks * 4 * m
            if blocks * 512 - cov < 128:
                cov = blocks * 512
            return cov

        # Process in chunks of up to 512 rows to keep scratch BOs compact
        if M_total <= 512:
            cov = _rtm2_covered(M_total)
            a_bf16 = self._ensure_scratch("_scratch_a_bf16", cov * K)
            c_bf16 = self._ensure_scratch("_scratch_c_bf16", cov * max_N)
            outputs = [torch.empty((M_total, dN), dtype=torch.bfloat16) for dN in out_Ns]
            y_ptrs = (ctypes.c_void_p * n_proj)(*(t.data_ptr() for t in outputs))
            rc = self._dll.xdna2_run_q4k_rtm2_multi(
                self._ctx,
                M_total,
                K,
                n_proj,
                N_arr,
                act_arr,
                ctypes.c_void_p(x_bf_full.data_ptr()),
                y_ptrs,
                w_bos,
                a_bf16.handle,
                c_bf16.handle,
            )
            if rc != 0:
                raise RuntimeError(f"xdna2_run_q4k_rtm2_multi failed with status {rc}")
            return outputs

        outputs = [torch.empty((M_total, dN), dtype=torch.bfloat16) for dN in out_Ns]
        a_bf16 = self._ensure_scratch("_scratch_a_bf16", 512 * K)
        c_bf16 = self._ensure_scratch("_scratch_c_bf16", 512 * max_N)
        for s0 in range(0, M_total, 512):
            s1 = min(s0 + 512, M_total)
            mc = s1 - s0
            x_ch = x_bf_full[s0:s1].contiguous()
            ch_outs = [torch.empty((mc, dN), dtype=torch.bfloat16) for dN in out_Ns]
            y_ptrs = (ctypes.c_void_p * n_proj)(*(t.data_ptr() for t in ch_outs))
            rc = self._dll.xdna2_run_q4k_rtm2_multi(
                self._ctx,
                mc,
                K,
                n_proj,
                N_arr,
                act_arr,
                ctypes.c_void_p(x_ch.data_ptr()),
                y_ptrs,
                w_bos,
                a_bf16.handle,
                c_bf16.handle,
            )
            if rc != 0:
                raise RuntimeError(f"xdna2_run_q4k_rtm2_multi failed with status {rc}")
            for dst, src in zip(outputs, ch_outs):
                dst[s0:s1] = src
        return outputs

    def lm_head_topk_rtm2(
        self,
        x_bf16: torch.Tensor,
        chunks: Sequence[Tuple[int, int, int, Xdna2U8Buffer]],
        K: int,
        top_k: int = 1,
        logit_scale: float = 1.0,
        logit_scale_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Streaming BF16 lm_head top-k (or argmax) directly out of NPU scratch BO (zero 170 MB FP32 alloc!)."""
        assert self.has_rtm2, "mm_rtm2_glu.xclbin not registered"
        assert x_bf16.ndim == 2 and x_bf16.shape[1] == K
        M_total = x_bf16.shape[0]
        if x_bf16.dtype == torch.bfloat16 and x_bf16.device.type == "cpu" and x_bf16.is_contiguous():
            x_bf = x_bf16
        else:
            x_bf = x_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

        n_c = len(chunks)
        r0_arr = (ctypes.c_uint32 * n_c)(*(c[0] for c in chunks))
        nr_arr = (ctypes.c_uint32 * n_c)(*(c[1] for c in chunks))
        np_arr = (ctypes.c_uint32 * n_c)(*(c[2] for c in chunks))
        bo_arr = (ctypes.c_void_p * n_c)(*(c[3].handle for c in chunks))
        max_np = max(c[2] for c in chunks)
        ls_ptr = ctypes.c_void_p(logit_scale_vec.data_ptr()) if logit_scale_vec is not None else None

        vals = torch.empty((M_total, top_k), dtype=torch.float32)
        ids = torch.empty((M_total, top_k), dtype=torch.int32)
        a_bf16 = self._ensure_scratch("_scratch_a_bf16", min(M_total, 512) * K if M_total > 512 else max(64, ((M_total + 63) // 64) * 64) * K)
        c_bf16 = self._ensure_scratch("_scratch_c_bf16", min(M_total, 512) * max_np if M_total > 512 else max(64, ((M_total + 63) // 64) * 64) * max_np)

        for s0 in range(0, M_total, 512):
            s1 = min(s0 + 512, M_total)
            mc = s1 - s0
            xc = x_bf[s0:s1] if (s0 == 0 and s1 == M_total) else x_bf[s0:s1].contiguous()
            vc = vals[s0:s1] if (s0 == 0 and s1 == M_total) else torch.empty((mc, top_k), dtype=torch.float32)
            ic = ids[s0:s1] if (s0 == 0 and s1 == M_total) else torch.empty((mc, top_k), dtype=torch.int32)
            rc = self._dll.xdna2_run_q4k_rtm2_lm_head_topk(
                self._ctx, mc, K, n_c, r0_arr, nr_arr, np_arr, bo_arr,
                ctypes.c_void_p(xc.data_ptr()), a_bf16.handle, c_bf16.handle,
                top_k, float(logit_scale), ls_ptr, ctypes.c_void_p(vc.data_ptr()), ctypes.c_void_p(ic.data_ptr()),
            )
            if rc != 0:
                raise RuntimeError(f"xdna2_run_q4k_rtm2_lm_head_topk failed with status {rc}")
            if s0 != 0 or s1 != M_total:
                vals[s0:s1] = vc
                ids[s0:s1] = ic
        return vals, ids

    def rmsnorm_f32_to_bf16(self, out_bf16: torch.Tensor, x_f32: torch.Tensor, w_f32: torch.Tensor, eps: float) -> None:
        M, H = x_f32.shape[0], x_f32.shape[-1]
        self._dll.xdna2_rmsnorm_f32_to_bf16(
            ctypes.c_void_p(out_bf16.data_ptr()), ctypes.c_void_p(x_f32.data_ptr()),
            ctypes.c_void_p(w_f32.data_ptr()), M, H, float(eps),
        )

    def add_bf16_and_rmsnorm(
        self, resid_f32: torch.Tensor, delta_bf16: torch.Tensor,
        next_norm_w: Optional[torch.Tensor], out_bf16: Optional[torch.Tensor], eps: float,
    ) -> None:
        M, H = resid_f32.shape[0], resid_f32.shape[-1]
        self._dll.xdna2_add_bf16_and_rmsnorm(
            ctypes.c_void_p(resid_f32.data_ptr()), ctypes.c_void_p(delta_bf16.data_ptr()),
            ctypes.c_void_p(next_norm_w.data_ptr()) if next_norm_w is not None else None,
            ctypes.c_void_p(out_bf16.data_ptr()) if out_bf16 is not None else None,
            M, H, float(eps),
        )

    def l2norm_f32_to_bf16(self, x_f32: torch.Tensor, out_bf16: Optional[torch.Tensor], inplace_f32: bool = True) -> None:
        M, H = x_f32.shape[0], x_f32.shape[-1]
        self._dll.xdna2_l2norm_f32_to_bf16(
            ctypes.c_void_p(x_f32.data_ptr()),
            ctypes.c_void_p(out_bf16.data_ptr()) if out_bf16 is not None else None,
            M, H, 1 if inplace_f32 else 0,
        )

    def dory_interp_l2norm(
        self, h_f32: torch.Tensor, delta_bf16: torch.Tensor, rate_f32: torch.Tensor,
        out_bf16: Optional[torch.Tensor], norm_next: bool = True,
    ) -> None:
        M, H = h_f32.shape[0], h_f32.shape[-1]
        self._dll.xdna2_dory_interp_l2norm(
            ctypes.c_void_p(h_f32.data_ptr()), ctypes.c_void_p(delta_bf16.data_ptr()),
            ctypes.c_void_p(rate_f32.data_ptr()),
            ctypes.c_void_p(out_bf16.data_ptr()) if out_bf16 is not None else None,
            M, H, 1 if norm_next else 0,
        )

    def dory_silu_l2norm(
        self, out_bf16: torch.Tensor, gu_cat_bf16: torch.Tensor, up_col_offset: int,
        suv_gate: torch.Tensor, suv_up: torch.Tensor,
    ) -> None:
        M = gu_cat_bf16.shape[0]
        stride = gu_cat_bf16.shape[1]
        I = suv_gate.numel()
        base = gu_cat_bf16.data_ptr()
        self._dll.xdna2_dory_silu_l2norm(
            ctypes.c_void_p(out_bf16.data_ptr()),
            ctypes.c_void_p(base), stride,
            ctypes.c_void_p(base + up_col_offset * 2), stride,
            ctypes.c_void_p(suv_gate.data_ptr()), ctypes.c_void_p(suv_up.data_ptr()),
            M, I,
        )

    def fused_gqa_decode(
        self,
        qkv_cat_bf16: torch.Tensor,
        k_col_offset: int,
        v_col_offset: int,
        Hq: int,
        Hkv: int,
        D: int,
        cos_pos: torch.Tensor,
        sin_pos: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        write_pos: torch.Tensor,
        start_pos: torch.Tensor,
        should_write: bool,
        attn_scale: float,
        out_bf16: torch.Tensor,
        q_scale: Optional[torch.Tensor] = None,
        l2_norm_qk: bool = False,
        g_col_offset: Optional[int] = None,
        gate_scale: Optional[torch.Tensor] = None,
    ) -> None:
        B = qkv_cat_bf16.shape[0]
        stride = qkv_cat_bf16.shape[1]
        max_len = k_cache.shape[2]
        base = qkv_cat_bf16.data_ptr()
        g_ptr = ctypes.c_void_p(base + g_col_offset * 2) if g_col_offset is not None else None
        gs_ptr = ctypes.c_void_p(gate_scale.data_ptr()) if gate_scale is not None else None
        qs_ptr = ctypes.c_void_p(q_scale.data_ptr()) if q_scale is not None else None
        self._dll.xdna2_fused_gqa_decode(
            B, Hq, Hkv, D, max_len,
            ctypes.c_void_p(base), stride,
            ctypes.c_void_p(base + k_col_offset * 2), stride,
            ctypes.c_void_p(base + v_col_offset * 2), stride,
            ctypes.c_void_p(cos_pos.data_ptr()), ctypes.c_void_p(sin_pos.data_ptr()),
            qs_ptr, 1 if l2_norm_qk else 0,
            ctypes.c_void_p(k_cache.data_ptr()), ctypes.c_void_p(v_cache.data_ptr()),
            ctypes.c_void_p(write_pos.data_ptr()), ctypes.c_void_p(start_pos.data_ptr()),
            1 if should_write else 0, float(attn_scale),
            g_ptr, stride if g_ptr is not None else 0, gs_ptr,
            ctypes.c_void_p(out_bf16.data_ptr()),
        )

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
