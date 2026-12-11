"""Live hardware verification of ALL Dory 1.0-4B & Nanbeige 4.2-3B projection shapes on AMD XDNA2 NPU."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from npu_deli.q4_1 import dequant_q4_1_nx, pack_q4_1_nx, reorder_q4_1_for_dequant
from npu_deli.xdna2_backend import Xdna2DeliBackend


def xrt_completions() -> int:
    out = subprocess.check_output(
        [r"C:\Windows\System32\AMD\xrt-smi.exe", "examine", "-r", "aie-partitions"],
        text=True,
        stderr=subprocess.STDOUT,
        timeout=10,
    )
    total = 0
    for line in out.splitlines():
        if "Command" in line or "Completions" in line:
            pass
    # Parse numeric completions column in xrt-smi table if present, also return raw lines
    return out


def gpu_vram_mib() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return out
    except Exception as e:
        return f"n/a ({e})"


def main() -> None:
    torch.manual_seed(42)
    print("GPU before:", gpu_vram_mib())
    be = Xdna2DeliBackend(lm_head_xclbin=None)
    print("Opened AMD XDNA2 Strix Point NPU (dequant.xclbin + mm.xclbin)!")

    # Every unique projection shape in Dory 1.0-4B and Nanbeige 4.2-3B!
    shapes = [
        ("Dory q/g_proj",        256, 2560, 4096, 0),
        ("Dory k/v_proj",        256, 2560, 1024, 0),
        ("Dory o_proj",          256, 4096, 2560, 0),
        ("Dory gate_proj(SiLU)", 256, 2560, 7168, 2),
        ("Dory up_proj",         256, 2560, 7168, 0),
        ("Dory down_proj",       256, 7168, 2560, 0),
        ("Nanbeige q_proj",      256, 3072, 6144, 0),
        ("Nanbeige k/v_proj",    256, 3072, 1024, 0),
        ("Nanbeige o_proj",      256, 6144, 3072, 0),
        ("Nanbeige gate(SiLU)",  256, 3072, 10752, 2),
        ("Nanbeige up_proj",     256, 3072, 10752, 0),
        ("Nanbeige down_proj",   256, 10752, 3072, 0),
        ("Basil attn_qkv",       256, 2048, 6144, 0),
        ("Basil attn_out",       256, 2048, 2048, 0),
        ("Basil mlp.0",          256, 2048, 8192, 0),
        ("Basil mlp.2",          256, 8192, 2048, 0),
    ]

    all_ok = True
    for name, M, K, N, act in shapes:
        x = (torch.randn(M, K) * 0.5).to(torch.bfloat16)
        w = torch.randn(N, K) * 0.04
        q4_blocks, _ = pack_q4_1_nx(w)
        w_deq = dequant_q4_1_nx(q4_blocks).to(torch.bfloat16)
        y_ref = x.float() @ w_deq.float().T
        if act == 2:
            y_ref = F.silu(y_ref)

        w_re = reorder_q4_1_for_dequant(q4_blocks, vertical_blocks=2, interleave_bytes=0)
        w_bo = be.alloc_u8(w_re.size)
        w_bo.copy_from(w_re)

        # Warmup (compiles + caches ELF for this shape)
        _ = be.linear_batched_q4_1(x, w_bo, K, N, act_mode=act)
        t0 = time.perf_counter()
        y_npu = be.linear_batched_q4_1(x, w_bo, K, N, act_mode=act).float()
        dt = (time.perf_counter() - t0) * 1000.0
        cos = F.cosine_similarity(y_npu.reshape(-1), y_ref.reshape(-1), dim=0).item()
        rel = (y_npu - y_ref).norm().item() / max(y_ref.norm().item(), 1e-8)
        gflops = (2.0 * M * K * N) / (dt / 1000.0) / 1e9
        ok = cos > 0.999 and rel < 0.025
        all_ok = all_ok and ok
        print(f"  {name:22s} ({M}x{K}->{N}, act={act}): cos={cos:.6f} rel={rel:.5f} {dt:6.2f}ms ({gflops:6.1f} GF/s) {'PASS' if ok else 'FAIL'}")
        w_bo.close()

    print("\nNPU Stats:", be.stats())
    print("GPU after:", gpu_vram_mib())
    xrt_out = xrt_completions()
    for line in xrt_out.splitlines():
        if any(k in line for k in ("NPU", "Context", "Command", "PID", "Total", "Instr", "Exec")):
            print("  XRT:", line.strip())
    be.close()
    assert all_ok, "One or more NPU kernel shape tests failed!"
    print("\nALL 12 DORY + NANBEIGE 4.2 NPU SHAPES PASSED ON LIVE AMD XDNA2 SILICON!")


if __name__ == "__main__":
    main()
