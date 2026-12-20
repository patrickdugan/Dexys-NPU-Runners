"""Live AMD Ryzen AI XDNA2 NPU verification & dual-timescale recurrence benchmark for HRM-Text-1B."""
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

from npu_deli.deli_hooks import DeliHookBus
from npu_deli.hrm_text_runner import HrmTextNPURunner, format_hrm_prompt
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
    ap = argparse.ArgumentParser(description="Live AMD XDNA2 NPU verification for Sapient HRM-Text-1B")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--stream-layers", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    proc = psutil.Process(os.getpid())
    vram_before = process_gpu_vram_mib()
    print(f"=== Sapient HRM-Text-1B AMD XDNA2 NPU Verification ({args.model_dir.name}) ===", flush=True)

    t0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    runner = HrmTextNPURunner(
        args.model_dir,
        backend=backend,
        use_npu=True,
        fast_mode=True,
        stream_layers=True if args.stream_layers else None,
    )
    load_s = time.perf_counter() - t0
    rss_load = proc.memory_info().rss / (1024**3)
    print(
        f"Loaded {args.model_dir.name} (16L L + 16L H, default {runner.default_h_cycles}x{runner.default_l_cycles} -> "
        f"{runner.default_h_cycles*(runner.default_l_cycles+1)*runner.num_layers_per_stack} logical layers, "
        f"D={runner.hidden_size}, I={runner.intermediate_size}, has_rtm2={backend.has_rtm2}) in {load_s:.2f}s | "
        f"RSS={rss_load:.2f} GB | VRAM={vram_before} MiB",
        flush=True,
    )

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    report: dict = {
        "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
        "model": args.model_dir.name,
        "architecture": f"Dual-timescale HRM (16L L + 16L H, default H={runner.default_h_cycles} x L={runner.default_l_cycles} -> 128 logical layers)",
        "hidden_size": runner.hidden_size,
        "intermediate_size": runner.intermediate_size,
        "num_layers_per_stack": runner.num_layers_per_stack,
        "num_heads": runner.num_heads,
        "head_dim": runner.head_dim,
        "vocab_size": runner.vocab_size,
        "prefix_lm": runner.prefix_lm,
        "stream_layers": runner.stream_layers,
        "has_rtm2": bool(backend.has_rtm2),
        "pmode": "turbo",
        "load_s": round(load_s, 3),
        "process_gpu_vram_before_mib": vram_before,
        "shape_parity": [],
    }

    try:
        # 1. Per-shape live AMD XDNA2 vs CPU Q4_1 parity (100% 512-aligned!)
        print("\n[1/3] Per-shape live NPU vs CPU Q4_1 parity (M=64, 100% 512-aligned):", flush=True)
        torch.manual_seed(42)
        shapes = [
            ("L_gqkv_fused", "model.L_module.layers.0.attn.gqkv_proj.weight", runner.hidden_size, "lin"),
            ("L_o_proj", "model.L_module.layers.0.attn.o_proj.weight", runner.hidden_size, "lin"),
            ("L_swiglu_fused", "model.L_module.layers.0.mlp.gate_proj.weight", runner.hidden_size, "glu_L"),
            ("L_down_proj", "model.L_module.layers.0.mlp.down_proj.weight", runner.intermediate_size, "lin"),
            ("H_gqkv_fused", "model.H_module.layers.0.attn.gqkv_proj.weight", runner.hidden_size, "lin"),
            ("H_swiglu_fused", "model.H_module.layers.0.mlp.gate_proj.weight", runner.hidden_size, "glu_H"),
            ("lm_head", "lm_head.weight", runner.hidden_size, "lin"),
        ]
        for label, wname, K, kind in shapes:
            x = torch.randn(64, K, dtype=torch.float32) * 0.5
            if kind in ("glu_L", "glu_H"):
                mod = "L_module" if kind == "glu_L" else "H_module"
                g = f"model.{mod}.layers.0.mlp.gate_proj.weight"
                u = f"model.{mod}.layers.0.mlp.up_proj.weight"
                _ = runner._swiglu(g, u, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = runner._swiglu(g, u, x, use_npu=True)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = runner._swiglu(g, u, x, use_npu=False)
            else:
                _ = runner._linear(wname, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = runner._linear(wname, x, use_npu=True)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = runner._linear(wname, x, use_npu=False)

            cos = F.cosine_similarity(y_npu.reshape(-1), y_cpu.reshape(-1), dim=0).item()
            N_out = int(y_npu.shape[-1])
            report["shape_parity"].append({"name": label, "shape": [64, K, N_out], "cos": round(cos, 6), "ms": round(ms, 2)})
            print(f"  {label:15s} (64x{K:5d}->{N_out:5d}): cos={cos:.6f}  {ms:6.2f} ms", flush=True)
            assert cos > 0.998, f"Low NPU cosine for {label}: {cos}"

        # 2. Full 2x3 (128 logical layers!) live NPU vs CPU Q4_1 parity + DeliHookBus audit
        print("\n[2/3] Full 2x3 (128 logical layers) PrefixLM NPU vs CPU Q4_1 parity + DeliHookBus audit:", flush=True)
        probe_prompt = format_hrm_prompt("Explain why the sky is blue.", condition="synth,cot")
        probe_ids = torch.tensor([list(tok.encode(probe_prompt, add_special_tokens=False).ids)], dtype=torch.long)
        tti = torch.ones_like(probe_ids)
        hooks = DeliHookBus()
        hooks.add_capture(lambda s: s.sublayer in ("resid_post", "stack_norm"), last_token_only=True)

        runner.fast_mode = False
        t0 = time.perf_counter()
        logits_npu = runner.forward(probe_ids, n_loops=2, l_cycles=3, token_type_ids=tti, use_npu=True, hooks=hooks)
        dt_npu = time.perf_counter() - t0
        t0 = time.perf_counter()
        logits_cpu = runner.forward(probe_ids, n_loops=2, l_cycles=3, token_type_ids=tti, use_npu=False)
        dt_cpu = time.perf_counter() - t0
        runner.fast_mode = True

        logit_cos = F.cosine_similarity(logits_npu[0, -1], logits_cpu[0, -1], dim=0).item()
        top1_npu = int(logits_npu[0, -1].argmax().item())
        top1_cpu = int(logits_cpu[0, -1].argmax().item())
        # 2 * (3 + 1) = 8 stack invocations * (16 resid_post + 1 stack_norm) = 136 hook sites!
        expected_hooks = 2 * (3 + 1) * (runner.num_layers_per_stack + 1)
        speedup = dt_cpu / max(dt_npu, 1e-6)
        report["full_forward_parity"] = {
            "h_cycles": 2,
            "l_cycles": 3,
            "executed_layers": 128,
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
            f"{dt_npu:.2f}s NPU vs {dt_cpu:.2f}s CPU ({speedup:.1f}x) | hooks={len(hooks.captures)}/{expected_hooks}",
            flush=True,
        )
        assert logit_cos > 0.990, f"Low 128-layer logit cosine: {logit_cos}"
        assert len(hooks.captures) == expected_hooks, f"Hook mismatch: {len(hooks.captures)} vs {expected_hooks}"

        # 3. Elastic dual-timescale (H_cycles, L_cycles) generation sweep on live AMD XDNA2
        print("\n[3/3] Elastic dual-timescale (H, L) generation sweep (synth,cot; 0 MiB GPU VRAM):", flush=True)
        configs = [(1, 1), (1, 2), (2, 2), (2, 3)]
        report["recurrence_sweep"] = []
        for Hc, Lc in configs:
            c0 = proc.cpu_times()
            out_ids, gst = runner.generate_greedy(
                probe_ids, max_new_tokens=args.max_tokens, n_loops=Hc, l_cycles=Lc, kv_mode="per_loop", prefix_lm_prompt=True, return_stats=True
            )
            c1 = proc.cpu_times()
            tot_s = gst.prefill_s + gst.decode_s
            cpu_c = ((c1.user - c0.user) + (c1.system - c0.system)) / max(tot_s, 1e-6)
            rss_gb = proc.memory_info().rss / (1024**3)
            v_now = process_gpu_vram_mib()
            text = tok.decode(out_ids).strip()
            entry = {
                "h_cycles": Hc,
                "l_cycles": Lc,
                "executed_layers": gst.executed_layers,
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
                f"  H={Hc},L={Lc} ({gst.executed_layers:3d} L): prefill={gst.prefill_tps:5.1f} tok/s | "
                f"decode={gst.decode_tps:5.2f} tok/s ({gst.generated_tokens} tok) | CPU={cpu_c:.2f}c | "
                f"RSS={rss_gb:.2f} GB | VRAM={v_now} MiB | out={text[:68]!r}",
                flush=True,
            )

        report["process_gpu_vram_after_mib"] = process_gpu_vram_mib()
        out_path = args.out or (Path(__file__).resolve().parent / "results" / "hrm_text_1b_npu_verification.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved HRM-Text-1B NPU verification -> {out_path}", flush=True)
    finally:
        runner.close()
        backend.close()


if __name__ == "__main__":
    main()
