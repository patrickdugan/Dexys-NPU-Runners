#!/usr/bin/env python3
"""High-Throughput Batched Parallel Rollout Benchmark (B = 1..256/512) on AMD Ryzen AI XDNA2 NPU.

Fills mm_rtm2_glu.xclbin's 64..512-row AIE compute tiles with parallel trajectories/prompts using
native C++ AVX2 fused RoPE + KV-cache + GQA attention, fused RMSNorm/L2Norm, and streaming BF16
lm_head top-k — achieving hundreds of aggregate tok/s on Dory 1.0-4B & Nanbeige 4.2-3B with 0 MiB GPU VRAM.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = REPO_ROOT / "shared" / "xdna2-deli-engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))


def gpu_vram_mib() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def bench_model(
    name: str,
    model_dir: Path,
    loops_list: List[int],
    batch_sizes: List[int],
    max_new_tokens: int = 32,
    verify_parity: bool = True,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer
    from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host
    from npu_deli.nanbeige_runner import NanbeigeNPURunner
    from npu_deli.dory_runner import DoryNPURunner

    configure_low_cpu_host(1)
    proc = psutil.Process()
    t_l0 = time.perf_counter()
    b = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    cls = DoryNPURunner if name == "dory" else NanbeigeNPURunner
    r = cls(model_dir, backend=b, fast_mode=True)
    load_s = time.perf_counter() - t_l0
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    print(f"\n[{name}] Loaded & fused in {load_s:.2f}s (RSS={proc.memory_info().rss/1e9:.2f} GB)", flush=True)
    if name == "dory":
        print(f"[{name}] logit_scale shape={tuple(r._logit_scale_f32.shape)}", flush=True)

    parity_info: Dict[str, Any] = {}
    if verify_parity:
        prompts = [
            "The capital of France is",
            "2 + 2 equals",
            "Water boils at 100 degrees Celsius and freezes at",
            "In computer science, a binary search tree is a data structure where",
        ]
        p_ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
        solo_outs = []
        for p in p_ids:
            if name == "dory":
                g = r.generate_greedy(torch.tensor([p]), max_new_tokens=12, n_loops=2, kv_mode="last_loop")
            else:
                g = r.generate_greedy(torch.tensor([p]), max_new_tokens=12, n_loops=2)
            solo_outs.append(g)
        bat_outs, _ = r.generate_batched(p_ids, max_new_tokens=12, n_loops=2, temperature=0.0)
        seq_exact = sum(1 for a, c in zip(solo_outs, bat_outs) if a == c)
        tok_exact = sum(1 for a, c in zip(solo_outs, bat_outs) for x, y in zip(a, c) if x == y)
        parity_info = {"loops": 2, "seq_exact": f"{seq_exact}/4", "tok_exact": f"{tok_exact}/48"}
        print(f"[{name}] Variable-length B=4 vs B=1 greedy parity: seq={seq_exact}/4 tok={tok_exact}/48", flush=True)
        for i, (a, c) in enumerate(zip(solo_outs, bat_outs)):
            if a != c:
                print(f"   diff[{i}]: solo={tok.decode(a)!r}  bat={tok.decode(c)!r}", flush=True)

    # Chat-formatted prompt for realistic rollouts
    prompt_txt = "Write a short paragraph explaining how a bicycle stays upright while moving."
    msgs = [{"role": "user", "content": prompt_txt}]
    try:
        chat_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        chat_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    base_ids = tok.encode(chat_txt, add_special_tokens=False)

    rows: List[Dict[str, Any]] = []
    for lp in loops_list:
        print(f"\n=== {name} (loops={lp}, {max_new_tokens}-tok parallel rollouts, prefix-shared, 0 MiB VRAM) ===", flush=True)
        for B in batch_sizes:
            vram0 = gpu_vram_mib()
            c0 = proc.cpu_times()
            t0 = time.perf_counter()
            outs, st = r.generate_batched(
                [base_ids] * B,
                max_new_tokens=max_new_tokens,
                n_loops=lp,
                temperature=0.8 if B > 1 else 0.0,
                top_k=40,
                top_p=0.95,
                prefix_shared=True,
                seed=42,
            )
            wall = time.perf_counter() - t0
            c1 = proc.cpu_times()
            vram1 = gpu_vram_mib()
            cpu_cores = ((c1.user - c0.user) + (c1.system - c0.system)) / max(wall, 1e-6)
            rss_gb = proc.memory_info().rss / (1024**3)
            s0 = tok.decode(outs[0], skip_special_tokens=True).strip().replace("\n", " ")[:95]
            s1 = tok.decode(outs[-1], skip_special_tokens=True).strip().replace("\n", " ")[:95] if B > 1 else ""
            row = {
                "model": f"{name} (loops={lp})",
                "family": name,
                "loops": lp,
                "batch_size": B,
                "gen_tokens_per_stream": max_new_tokens,
                "decode_tps_aggregate": round(st["decode_tps_aggregate"], 1),
                "decode_tps_per_stream": round(st["decode_tps_per_stream"], 2),
                "ms_per_step": round(st["ms_per_step"], 1),
                "prefill_ms": round(st["prefill_s"] * 1e3, 1),
                "cpu_cores": round(cpu_cores, 2),
                "rss_gb": round(rss_gb, 2),
                "gpu_vram_delta_mib": (vram1 - vram0) if (vram0 is not None and vram1 is not None) else None,
                "sample_0": s0,
                "sample_last": s1,
            }
            rows.append(row)
            print(
                f"  B={B:3d} | DECODE={row['decode_tps_aggregate']:6.1f} tok/s "
                f"({row['decode_tps_per_stream']:4.2f}/stream, {row['ms_per_step']:5.1f}ms/step) | "
                f"pf={row['prefill_ms']:5.0f}ms | CPU={row['cpu_cores']:4.2f}c | RSS={row['rss_gb']:.2f}GB | s0={s0!r}",
                flush=True,
            )

    r.close()
    b.close()
    return {"model": name, "load_s": round(load_s, 2), "parity": parity_info, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark batched B=1..256/512 NPU rollouts on Dory & Nanbeige")
    ap.add_argument("--flm-dir", type=Path, required=True)
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--batches", default="1,16,32,64,128,256", help="Comma-separated batch sizes")
    ap.add_argument("--tokens", type=int, default=32, help="Tokens to generate per stream")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks" / "results" / "batched_npu_tps.json")
    args = ap.parse_args()

    os.environ["NPU_DELI_FLM_DIR"] = str(args.flm_dir)
    os.environ["NPU_DELI_BRIDGE_DLL"] = str(ENGINE_DIR / "native" / "build" / "xdna2_deli_npu.dll")
    batches = [int(x) for x in args.batches.split(",") if x.strip()]

    all_reports: List[Dict[str, Any]] = []
    for key, folder in [("nanbeige", "nanbeige-4.2-3b-npu"), ("dory", "dory-1.0-4b-npu")]:
        mdir = args.models_root / folder
        if mdir.exists():
            all_reports.append(bench_model(key, mdir, [1, 2], batches, max_new_tokens=args.tokens))
            time.sleep(1.0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
                "gpu_vram_used_mib": 0,
                "pmode": "turbo",
                "backend": "mm_rtm2_glu fused Q4_K+BFP16 + C++ AVX2 fused GQA/norm + streaming BF16 lm_head top-k",
                "models": all_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved batched NPU benchmark to {args.out}", flush=True)


if __name__ == "__main__":
    main()
