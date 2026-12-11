#!/usr/bin/env python3
"""Live AMD XDNA2 NPU verification & benchmark for Nanbeige 4.2-3B & 4.3-3B (Q4_1 checkpoint or direct GGUF)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import psutil
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "shared" / "xdna2-deli-engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from npu_deli.deli_hooks import DeliHookBus
from npu_deli.nanbeige_runner import NanbeigeNPURunner
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Live AMD XDNA2 NPU verification for Nanbeige 4.2 / 4.3")
    ap.add_argument("--model-path", type=Path, required=True, help="Converted Q4_1 checkpoint folder OR direct .gguf file")
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="Tokenizer folder or HF repo ID (required if --model-path is .gguf without sibling tokenizer)")
    ap.add_argument("--prompt", type=str, default="Write a short paragraph explaining how a bicycle stays upright while moving.")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 64])
    ap.add_argument("--pmode", default="turbo")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "nanbeige_npu_verification.json")
    args = ap.parse_args()

    configure_low_cpu_host(1)
    proc = psutil.Process()
    vram0 = gpu_vram_mib()

    print(f"=== Nanbeige AMD XDNA2 NPU Verification ({args.model_path.name}) ===", flush=True)
    t_l0 = time.perf_counter()
    tok_src = args.tokenizer_dir or (args.model_path if args.model_path.is_dir() else "Nanbeige/Nanbeige4.2-3B")
    tok = AutoTokenizer.from_pretrained(str(tok_src))
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=args.pmode)
    runner = NanbeigeNPURunner(args.model_path, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t_l0
    print(
        f"Loaded {args.model_path.name} (layers={runner.num_layers}, loops={runner.default_loops}, "
        f"rope_theta={runner.rope_theta:.0f}, has_rtm2={backend.has_rtm2}) in {load_s:.2f}s",
        flush=True,
    )

    report: Dict[str, Any] = {
        "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
        "model_path": args.model_path.name,
        "format": "gguf_direct" if args.model_path.is_file() else "xdna2_deli_q4_1_v1",
        "rope_theta": runner.rope_theta,
        "num_layers": runner.num_layers,
        "default_loops": runner.default_loops,
        "has_rtm2": backend.has_rtm2,
        "load_s": round(load_s, 2),
        "gpu_vram_before_mib": vram0,
        "parity": {},
        "benchmarks": [],
    }

    try:
        # 1. Parity & DeliHookBus audit on short prompt (loops=2)
        test_ids = torch.tensor([tok.encode("The capital of France is", add_special_tokens=True)], dtype=torch.long)
        hooks = DeliHookBus()
        hooks.add_capture(lambda s: s.sublayer in ("resid_post", "final_norm"), last_token_only=True)
        lg_npu = runner.forward(test_ids, n_loops=2, hooks=hooks, use_npu=True)[:, -1, :].float()
        lg_cpu = runner.forward(test_ids, n_loops=2, use_npu=False)[:, -1, :].float()
        cos = F.cosine_similarity(lg_npu.reshape(-1), lg_cpu.reshape(-1), dim=0).item()
        t_npu = int(lg_npu.argmax().item())
        t_cpu = int(lg_cpu.argmax().item())
        report["parity"] = {
            "prompt": "The capital of France is",
            "loops": 2,
            "logit_cosine_npu_vs_cpu_ref": round(cos, 6),
            "top1_npu": {"id": t_npu, "text": tok.decode([t_npu])},
            "top1_cpu": {"id": t_cpu, "text": tok.decode([t_cpu])},
            "top1_exact_match": t_npu == t_cpu,
            "captured_hooks": len(hooks.captures),
            "expected_hooks": runner.num_layers * 2 + 1,
        }
        print(
            f"[Parity] loops=2 logit_cos={cos:.6f} | top1 NPU={t_npu} ({tok.decode([t_npu])!r}) "
            f"vs CPU={t_cpu} ({tok.decode([t_cpu])!r}) | hooks={len(hooks.captures)}/{runner.num_layers * 2 + 1}",
            flush=True,
        )
        assert cos > 0.99, f"Low NPU parity: cos={cos}"
        assert len(hooks.captures) == runner.num_layers * 2 + 1

        # 2. Fast-mode vanilla & batched benchmarks
        runner.fast_mode = True
        msgs = [{"role": "user", "content": args.prompt}]
        try:
            chat_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            chat_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(chat_txt, add_special_tokens=False)

        # Warmup
        _ = runner.generate_batched([p_ids], max_new_tokens=2, n_loops=1, temperature=0.0, prefix_shared=True)

        for lp in (1, 2):
            for bs in args.batch_sizes:
                st0 = backend.stats()
                c0 = proc.cpu_times()
                v0 = gpu_vram_mib()
                outs, bstats = runner.generate_batched(
                    [p_ids] * bs,
                    max_new_tokens=args.max_tokens,
                    n_loops=lp,
                    temperature=0.0 if bs == 1 else 0.7,
                    seed=42,
                    prefix_shared=True,
                )
                c1 = proc.cpu_times()
                v1 = gpu_vram_mib()
                st1 = backend.stats()
                wall_s = bstats["prefill_s"] + bstats["decode_s"]
                cpu_cores = ((c1.user - c0.user) + (c1.system - c0.system)) / max(wall_s, 1e-6)
                rss_gb = proc.memory_info().rss / (1024**3)
                sample = tok.decode(outs[0], skip_special_tokens=True).strip().replace("\n", " ")[:140]
                row = {
                    "loops": lp,
                    "batch_size": bs,
                    "prompt_tokens": len(p_ids),
                    "gen_tokens_per_stream": len(outs[0]),
                    "prefill_s": round(bstats["prefill_s"], 3),
                    "decode_tps_aggregate": round(bstats["decode_tps_aggregate"], 2),
                    "decode_tps_per_stream": round(bstats["decode_tps_per_stream"], 2),
                    "ms_per_step": round(bstats["ms_per_step"], 1),
                    "cpu_cores": round(cpu_cores, 2),
                    "rss_gb": round(rss_gb, 2),
                    "npu_dispatches": (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"]),
                    "gpu_vram_delta_mib": (v1 - v0) if (v0 is not None and v1 is not None) else None,
                    "sample": sample,
                }
                report["benchmarks"].append(row)
                print(
                    f"  loops={lp} B={bs:3d} | decode={row['decode_tps_aggregate']:6.2f} tok/s "
                    f"({row['decode_tps_per_stream']:.2f}/stream, {row['ms_per_step']:.1f}ms/step) | "
                    f"CPU={cpu_cores:.2f}c | RSS={rss_gb:.2f}GB | sample={sample[:80]!r}",
                    flush=True,
                )

        report["gpu_vram_after_mib"] = gpu_vram_mib()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved Nanbeige NPU verification report -> {args.out}", flush=True)
    finally:
        runner.close()
        backend.close()


if __name__ == "__main__":
    main()
