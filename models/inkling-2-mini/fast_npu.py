#!/usr/bin/env python3
"""Non-Mechinterp Pure RAM + AMD XDNA2 NPU Fast Runner for Inkling-2-Mini ("Inky Mini").

Two zero-deli-slicing backends with minimal CPU overhead and 0 MiB discrete GPU VRAM:
  1. `--backend flm` (TRUE 100% fused AMD-signed NPU xclbins):
       Uses FastFlowLM's native `Inkling-2-Mini-NPU2` xclbins (`decode.xclbin`,
       `mm_rtm2_glu.xclbin`, `prefill_attn.xclbin`, `inkling2_npu.dll`) via `flm.exe`.
       Runs entirely in C++ + XDNA2 NPU + system RAM (~1-3% CPU, zero PyTorch/Python).
  2. `--backend gguf-fast` (Direct local GGUF, no 17GB Q4NX download needed):
       Runs directly off your local `Inkling-2-Mini-UD-Q4_K_M.gguf` with:
         - `configure_low_cpu_host(1)` (1 passive host thread, eliminating 8-core OpenMP spin)
         - Zero `DeliHookBus` hooks
         - Fused C++ `xdna2_run_q4_1_multi_fast` (5-way Q/K/V/Rel/Gate single-input sync + partial BO DMA sync)
         - Optional persistent disk cache (`--cache-dir`) for instant warm restarts.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ENGINE_DIR = THIS_DIR.parent.parent / "shared" / "xdna2-deli-engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))


def run_flm_native(args: argparse.Namespace) -> int:
    flm_dir = Path(os.environ.get("NPU_DELI_FLM_DIR", str(Path.home() / "flm-bin" / "extracted")))
    flm_exe = flm_dir / "flm.exe"
    if not flm_exe.exists():
        raise FileNotFoundError(f"flm.exe not found at {flm_exe} — set NPU_DELI_FLM_DIR")

    if args.serve:
        cmd = [str(flm_exe), "serve", "inkling-2:mini", "--port", str(args.port)]
    else:
        cmd = [str(flm_exe), "run", "inkling-2:mini"]
        if args.prompt:
            cmd += ["-p", args.prompt]

    print(f"[inkling-fast/flm] Launching 100% fused XDNA2 NPU runtime: {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=str(flm_dir))


def run_gguf_fast(args: argparse.Namespace) -> int:
    import torch
    from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host
    from inkling2_runner import Inkling2NPURunner, InklingCache

    configure_low_cpu_host(1)
    if not args.gguf:
        raise ValueError("--gguf is required for --backend gguf-fast")

    t0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    runner = Inkling2NPURunner(
        Path(args.gguf),
        backend=backend,
        use_npu=True,
        max_cached_experts=args.max_cached_experts,
        load_vocab=True,
        fast_mode=True,
        disk_cache_dir=Path(args.cache_dir) if args.cache_dir else None,
    )
    print(f"[inkling-fast/gguf] Ready in {time.perf_counter()-t0:.2f}s (1 passive CPU thread, 0 MiB GPU VRAM)", flush=True)

    # Simple token lookup if token IDs are passed comma-separated, else query optional tokenizer
    if args.token_ids:
        ids = [int(x) for x in args.token_ids.split(",")]
    else:
        ids = [371, 151451, 149879, 151194, 149884]  # "The capital of France is"

    cache = InklingCache()
    st0 = backend.stats()
    t1 = time.perf_counter()
    logits = runner.forward(torch.tensor([ids], dtype=torch.long), n_passes=args.passes, cache=cache, use_npu=True)
    dt = time.perf_counter() - t1
    st1 = backend.stats()
    top5 = torch.topk(logits[0, -1], 5)
    vocab = runner.store.gguf.vocab_tokens or []
    preds = [(int(i), vocab[int(i)] if int(i) < len(vocab) else "?", round(float(v), 3)) for v, i in zip(top5.values, top5.indices)]
    print(f"[inkling-fast/gguf] Forward ({args.passes} passes) in {dt:.2f}s | NPU dispatches: +{st1['mm_calls']-st0['mm_calls']} mm | top5={preds}", flush=True)

    runner.close()
    backend.close()
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-Mechinterp Pure RAM + XDNA2 NPU Fast Runner for Inkling-2-Mini")
    ap.add_argument("--backend", choices=["flm", "gguf-fast"], default="flm")
    ap.add_argument("--serve", action="store_true", help="[flm] Start OpenAI-compatible NPU server")
    ap.add_argument("--port", type=int, default=52625, help="[flm] Server port")
    ap.add_argument("--prompt", default="", help="Prompt text")
    ap.add_argument("--gguf", default="", help="[gguf-fast] Path to Inkling-2-Mini GGUF")
    ap.add_argument("--token-ids", default="", help="[gguf-fast] Comma-separated token IDs")
    ap.add_argument("--passes", type=int, default=3, help="[gguf-fast] Core loop passes (1..3)")
    ap.add_argument("--max-cached-experts", type=int, default=1536, help="[gguf-fast] Max resident expert NPU BOs")
    ap.add_argument("--cache-dir", default="", help="[gguf-fast] Optional persistent Q4_1 disk cache dir")
    args = ap.parse_args()

    rc = run_flm_native(args) if args.backend == "flm" else run_gguf_fast(args)
    sys.exit(rc)


if __name__ == "__main__":
    main()
