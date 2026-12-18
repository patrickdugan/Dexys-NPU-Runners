"""Live AMD Ryzen AI XDNA2 NPU verification & elastic depth benchmark for Data Goblin Aleph-A-1B."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.aleph_runner import AlephNPURunner, aleph_schedule
from npu_deli.deli_hooks import DeliHookBus
from npu_deli.xdna2_backend import Xdna2DeliBackend


def process_gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        pid = os.getpid()
        total = 0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                total += int(parts[1])
        return total
    except Exception:
        return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Live AMD XDNA2 NPU verification for Data Goblin Aleph-A-1B")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--loops-sweep", type=str, default="1,2,3,4")
    ap.add_argument("--stream-layers", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    proc = psutil.Process(os.getpid())
    vram_before = process_gpu_vram_mib()
    print(f"=== Data Goblin Aleph-A-1B AMD XDNA2 NPU Verification ({args.model_dir.name}) ===", flush=True)

    t0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    runner = AlephNPURunner(
        args.model_dir,
        backend=backend,
        use_npu=True,
        fast_mode=True,
        stream_layers=True if args.stream_layers else None,
    )
    load_s = time.perf_counter() - t0
    rss_load = proc.memory_info().rss / (1024**3)
    print(
        f"Loaded {args.model_dir.name} (14 physical -> 24 logical @ R=2,S=1, D={runner.hidden_size}, "
        f"H={runner.num_heads}Q/{runner.num_kv_heads}KV, shell_ff={runner.shell_ff}, core_ff={runner.core_ff}, "
        f"has_rtm2={backend.has_rtm2}) in {load_s:.2f}s | RSS={rss_load:.2f} GB | VRAM={vram_before} MiB",
        flush=True,
    )

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    report: dict = {
        "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
        "model": args.model_dir.name,
        "architecture": "14 physical blocks -> [0] + [1..10]*R + [11,12]*S + [13] (R=2, S=1 -> 24 logical)",
        "hidden_size": runner.hidden_size,
        "num_heads": runner.num_heads,
        "num_kv_heads": runner.num_kv_heads,
        "shell_ff": runner.shell_ff,
        "core_ff": runner.core_ff,
        "vocab_size": runner.vocab_size,
        "source_step": runner.cfg.get("source_step"),
        "source_positions": runner.cfg.get("source_positions"),
        "stream_layers": runner.stream_layers,
        "has_rtm2": bool(backend.has_rtm2),
        "pmode": "turbo",
        "load_s": round(load_s, 3),
        "process_gpu_vram_before_mib": vram_before,
        "shape_parity": [],
    }

    try:
        # 1. Per-shape live AMD XDNA2 vs CPU Q4_1 parity across shell, core (8960->9216 pad), and tied lm_head
        print("\n[1/3] Per-shape live NPU vs CPU Q4_1 parity (M=64):", flush=True)
        torch.manual_seed(42)
        shapes = [
            ("qkv_fused", 0, runner.hidden_size, "qkv"),
            ("o_proj", 0, runner.hidden_size, "o"),
            ("shell_swiglu", 0, runner.hidden_size, "glu"),
            ("shell_down", 0, runner.shell_ff, "down"),
            ("core_swiglu", 1, runner.hidden_size, "glu"),
            ("core_down_pad", 1, runner.core_ff, "down"),
            ("lm_head_tied", -1, runner.hidden_size, "lm"),
        ]
        for label, bidx, K, kind in shapes:
            x = torch.randn(64, K, dtype=torch.float32) * 0.5
            if kind == "qkv":
                _ = runner._linear_qkv(bidx, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = torch.cat(runner._linear_qkv(bidx, x, use_npu=True), dim=-1)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = torch.cat(runner._linear_qkv(bidx, x, use_npu=False), dim=-1)
            elif kind == "glu":
                _ = runner._swiglu(bidx, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = runner._swiglu(bidx, x, use_npu=True)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = runner._swiglu(bidx, x, use_npu=False)
            elif kind == "o":
                w = f"blocks.{bidx}.o.weight"
                _ = runner._linear(w, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = runner._linear(w, x, use_npu=True)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = runner._linear(w, x, use_npu=False)
            elif kind == "down":
                w = f"blocks.{bidx}.down.weight"
                _ = runner._linear(w, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = runner._linear(w, x, use_npu=True)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = runner._linear(w, x, use_npu=False)
            else:
                w = "lm_head.weight"
                _ = runner._linear(w, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = runner._linear(w, x, use_npu=True)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = runner._linear(w, x, use_npu=False)

            cos = F.cosine_similarity(y_npu.reshape(-1), y_cpu.reshape(-1), dim=0).item()
            N_out = int(y_npu.shape[-1])
            report["shape_parity"].append({"name": label, "shape": [64, K, N_out], "cos": round(cos, 6), "ms": round(ms, 2)})
            print(f"  {label:14s} (64x{K:5d}->{N_out:5d}): cos={cos:.6f}  {ms:6.2f} ms", flush=True)
            assert cos > 0.998, f"Low NPU cosine for {label}: {cos}"

        # 2. Full 24-block (R=2, S=1) NPU vs CPU Q4_1 parity + DeliHookBus 25/25 audit
        print("\n[2/3] Full 24-block (R=2, S=1) live NPU vs CPU Q4_1 parity + DeliHookBus audit:", flush=True)
        probe_prompt = "The capital of France is"
        probe_ids = torch.tensor([list(tok.encode(probe_prompt, add_special_tokens=False).ids)], dtype=torch.long)
        hooks = DeliHookBus()
        hooks.add_capture(lambda s: s.sublayer in ("resid_post", "final_norm"), last_token_only=True)

        runner.fast_mode = False
        t0 = time.perf_counter()
        logits_npu = runner.forward(probe_ids, n_loops=2, answer_passes=1, use_npu=True, hooks=hooks)
        dt_npu = time.perf_counter() - t0
        t0 = time.perf_counter()
        logits_cpu = runner.forward(probe_ids, n_loops=2, answer_passes=1, use_npu=False)
        dt_cpu = time.perf_counter() - t0
        runner.fast_mode = True

        logit_cos = F.cosine_similarity(logits_npu[0, -1], logits_cpu[0, -1], dim=0).item()
        top1_npu = int(logits_npu[0, -1].argmax().item())
        top1_cpu = int(logits_cpu[0, -1].argmax().item())
        expected_hooks = len(aleph_schedule(2, 1)) + 1  # 24 + 1 = 25
        speedup = dt_cpu / max(dt_npu, 1e-6)
        report["full_forward_parity"] = {
            "core_passes": 2,
            "answer_passes": 1,
            "executed_blocks": 24,
            "logit_cosine_npu_vs_cpu_q4_1": round(logit_cos, 6),
            "top1_npu": tok.decode([top1_npu]),
            "top1_cpu": tok.decode([top1_cpu]),
            "top1_match": top1_npu == top1_cpu,
            "npu_s": round(dt_npu, 3),
            "cpu_s": round(dt_cpu, 3),
            "speedup_vs_cpu": round(speedup, 2),
        }
        report["hook_audit"] = {"captured_sites": len(hooks.captures), "expected_sites": expected_hooks}
        print(
            f"  Logit cos={logit_cos:.6f} | top1 NPU={tok.decode([top1_npu])!r} CPU={tok.decode([top1_cpu])!r} | "
            f"{dt_npu:.3f}s NPU vs {dt_cpu:.2f}s CPU ({speedup:.1f}x) | hooks={len(hooks.captures)}/{expected_hooks}",
            flush=True,
        )
        assert logit_cos > 0.995, f"Low logit cosine: {logit_cos}"
        assert len(hooks.captures) == expected_hooks, f"Hook mismatch: {len(hooks.captures)} vs {expected_hooks}"

        # 3. Elastic core-pass generation sweep (R = 1, 2, 3, 4) on live AMD XDNA2
        print("\n[3/3] Elastic test-time recurrence sweep (R = 1, 2, 3, 4; 0 MiB GPU VRAM):", flush=True)
        gen_prompt = "In Python, a binary search function on a sorted list works by"
        gen_ids = torch.tensor([list(tok.encode(gen_prompt, add_special_tokens=False).ids)], dtype=torch.long)
        loops_list = [int(x) for x in args.loops_sweep.split(",") if x.strip()]
        report["recurrence_sweep"] = []
        for R in loops_list:
            c0 = proc.cpu_times()
            out_ids, gst = runner.generate_greedy(
                gen_ids, max_new_tokens=args.max_tokens, n_loops=R, answer_passes=1, kv_mode="per_loop", return_stats=True
            )
            c1 = proc.cpu_times()
            tot_s = gst.prefill_s + gst.decode_s
            cpu_c = ((c1.user - c0.user) + (c1.system - c0.system)) / max(tot_s, 1e-6)
            rss_gb = proc.memory_info().rss / (1024**3)
            v_now = process_gpu_vram_mib()
            text = tok.decode(out_ids).strip()
            entry = {
                "core_passes": R,
                "answer_passes": 1,
                "executed_blocks": gst.executed_blocks,
                "prompt_tokens": gst.prompt_tokens,
                "generated_tokens": gst.generated_tokens,
                "prefill_s": round(gst.prefill_s, 3),
                "prefill_tps": round(gst.prefill_tps, 2),
                "decode_s": round(gst.decode_s, 3),
                "decode_tps": round(gst.decode_tps, 2),
                "cpu_cores": round(cpu_c, 2),
                "rss_gb": round(rss_gb, 2),
                "npu_dispatches": gst.npu_dispatches,
                "process_gpu_vram_mib": v_now,
                "output": text,
            }
            report["recurrence_sweep"].append(entry)
            print(
                f"  R={R} ({gst.executed_blocks:2d} blk): prefill={gst.prefill_tps:5.1f} tok/s | "
                f"decode={gst.decode_tps:5.2f} tok/s ({gst.generated_tokens} tok) | CPU={cpu_c:.2f}c | "
                f"RSS={rss_gb:.2f} GB | VRAM={v_now} MiB | out={text[:68]!r}",
                flush=True,
            )

        report["process_gpu_vram_after_mib"] = process_gpu_vram_mib()
        out_path = args.out or (Path(__file__).resolve().parent / "results" / "aleph_a_1b_npu_verification.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved Aleph-A-1B NPU verification -> {out_path}", flush=True)
    finally:
        runner.close()
        backend.close()


if __name__ == "__main__":
    main()
