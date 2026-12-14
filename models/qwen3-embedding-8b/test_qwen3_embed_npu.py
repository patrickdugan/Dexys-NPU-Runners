#!/usr/bin/env python3
"""Live AMD XDNA2 NPU verification & benchmark for Qwen3-Embedding-8B.

Verifies:
  1. Per-shape live AMD XDNA2 NPU (`mm_rtm2_glu`) vs CPU Q4_1 parity across Qwen3-8B shapes
     (QKV fused [4096->6144], O [4096->4096], native on-NPU SwiGLU [4096->12288], Down [12288->4096])
  2. Full 36-layer live NPU vs CPU Q4_1 embedding cosine parity + 37-site DeliHookBus audit
  3. Official Qwen/Qwen3-Embedding-8B retrieval similarity matrix vs published BF16 reference
     ([[0.7493, 0.0751], [0.0880, 0.6318]]) + Matryoshka dim=512 Theta LAPE generation
  4. Packed varlen batching throughput (M=512 saturated AIE2P tile) with 0 MiB process GPU VRAM.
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
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "shared" / "xdna2-deli-engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from npu_deli.deli_hooks import DeliHookBus
from npu_deli.qwen3_embed_runner import (
    DEFAULT_RETRIEVAL_INSTRUCT,
    Qwen3EmbeddingNPURunner,
    format_qwen3_instruct,
)
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


def process_gpu_vram_mib() -> Optional[int]:
    try:
        pid_str = str(os.getpid())
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == pid_str:
                return int(parts[1])
        return 0
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Live AMD XDNA2 NPU verification for Qwen3-Embedding-8B")
    ap.add_argument("--model-dir", type=Path, required=True, help="Converted qwen3-embedding-8b-npu dir or .gguf")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--stream-layers", action="store_true", help="Force ultra-low-RAM (~150 MB) layer streaming mode")
    ap.add_argument("--resident", action="store_true", help="Force full resident BOs (~4.0 GB)")
    ap.add_argument("--pmode", default="turbo")
    ap.add_argument("--skip-cpu-full", action="store_true", help="Skip slow 36-layer CPU FP32 full-forward check")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "qwen3_embed_8b_npu_verification.json")
    args = ap.parse_args()

    configure_low_cpu_host(1)
    proc = psutil.Process()
    vram0 = process_gpu_vram_mib()
    stream_opt: Optional[bool] = True if args.stream_layers else (False if args.resident else None)

    print(f"=== Qwen3-Embedding-8B AMD XDNA2 NPU Verification ({args.model_dir.name}) ===", flush=True)
    t_l0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=args.pmode)
    runner = Qwen3EmbeddingNPURunner(
        args.model_dir,
        backend=backend,
        use_npu=True,
        fast_mode=False,
        stream_layers=stream_opt,
        tokenizer_path=args.tokenizer_dir,
    )
    load_s = time.perf_counter() - t_l0
    print(
        f"Loaded Qwen3-Embedding-8B (layers={runner.num_layers}, D={runner.hidden_size}, "
        f"stream_layers={runner.stream_layers}, has_rtm2={backend.has_rtm2}) in {load_s:.2f}s | "
        f"RSS={proc.memory_info().rss / (1024**3):.2f} GB | process_VRAM={vram0} MiB",
        flush=True,
    )

    report: Dict[str, Any] = {
        "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
        "model": args.model_dir.name,
        "format": runner.store.manifest.get("format", "unknown"),
        "num_layers": runner.num_layers,
        "hidden_size": runner.hidden_size,
        "stream_layers": runner.stream_layers,
        "has_rtm2": backend.has_rtm2,
        "pmode": args.pmode,
        "load_s": round(load_s, 3),
        "process_gpu_vram_before_mib": vram0,
        "shape_parity": [],
        "full_forward_parity": {},
        "hook_audit": {},
        "retrieval_benchmark": {},
        "theta_lape_benchmark": {},
        "throughput_benchmarks": [],
    }

    try:
        # 1. Per-shape live NPU vs CPU Q4_1 parity
        print("\n[1/4] Per-shape live NPU vs CPU Q4_1 parity (M=64):", flush=True)
        torch.manual_seed(0)
        x_h = (torch.randn(64, runner.hidden_size) * 0.3).to(torch.bfloat16)
        x_m = (torch.randn(64, runner.intermediate_size) * 0.3).to(torch.bfloat16)

        # Fused QKV
        qkv_names = runner._qkv_names[0]
        _ = runner.store.linear_multi(x_h, qkv_names, use_npu=True)
        t0 = time.perf_counter()
        qkv_npu = torch.cat([t.float() for t in runner.store.linear_multi(x_h, qkv_names, use_npu=True)], dim=-1)
        dt_qkv = (time.perf_counter() - t0) * 1e3
        qkv_cpu = torch.cat([t.float() for t in runner.store.linear_multi(x_h, qkv_names, use_npu=False)], dim=-1)
        cos_qkv = F.cosine_similarity(qkv_npu.reshape(-1), qkv_cpu.reshape(-1), dim=0).item()
        report["shape_parity"].append({"name": "qkv_fused", "shape": [64, 4096, 6144], "cos": round(cos_qkv, 6), "ms": round(dt_qkv, 2)})
        print(f"  qkv_fused    (64x4096->6144):  cos={cos_qkv:.6f}  {dt_qkv:6.2f} ms", flush=True)
        assert cos_qkv > 0.997

        # O proj
        _ = runner.store.linear(x_h, runner._o_names[0], use_npu=True)
        t0 = time.perf_counter()
        o_npu = runner.store.linear(x_h, runner._o_names[0], use_npu=True).float()
        dt_o = (time.perf_counter() - t0) * 1e3
        o_cpu = runner.store.linear(x_h, runner._o_names[0], use_npu=False).float()
        cos_o = F.cosine_similarity(o_npu.reshape(-1), o_cpu.reshape(-1), dim=0).item()
        report["shape_parity"].append({"name": "o_proj", "shape": [64, 4096, 4096], "cos": round(cos_o, 6), "ms": round(dt_o, 2)})
        print(f"  o_proj       (64x4096->4096):  cos={cos_o:.6f}  {dt_o:6.2f} ms", flush=True)
        assert cos_o > 0.997

        # Native on-NPU SwiGLU
        _ = runner.store.linear_glu(x_h, runner._gate_names[0], runner._up_names[0], use_npu=True)
        t0 = time.perf_counter()
        glu_npu = runner.store.linear_glu(x_h, runner._gate_names[0], runner._up_names[0], use_npu=True).float()
        dt_glu = (time.perf_counter() - t0) * 1e3
        glu_cpu = runner.store.linear_glu(x_h, runner._gate_names[0], runner._up_names[0], use_npu=False).float()
        cos_glu = F.cosine_similarity(glu_npu.reshape(-1), glu_cpu.reshape(-1), dim=0).item()
        report["shape_parity"].append({"name": "swiglu_fused", "shape": [64, 4096, 12288], "cos": round(cos_glu, 6), "ms": round(dt_glu, 2)})
        print(f"  swiglu_fused (64x4096->12288): cos={cos_glu:.6f}  {dt_glu:6.2f} ms", flush=True)
        assert cos_glu > 0.997

        # Down proj
        _ = runner.store.linear(x_m, runner._down_names[0], use_npu=True)
        t0 = time.perf_counter()
        dn_npu = runner.store.linear(x_m, runner._down_names[0], use_npu=True).float()
        dt_dn = (time.perf_counter() - t0) * 1e3
        dn_cpu = runner.store.linear(x_m, runner._down_names[0], use_npu=False).float()
        cos_dn = F.cosine_similarity(dn_npu.reshape(-1), dn_cpu.reshape(-1), dim=0).item()
        report["shape_parity"].append({"name": "down_proj", "shape": [64, 12288, 4096], "cos": round(cos_dn, 6), "ms": round(dt_dn, 2)})
        print(f"  down_proj    (64x12288->4096): cos={cos_dn:.6f}  {dt_dn:6.2f} ms", flush=True)
        assert cos_dn > 0.997

        # 2. Full 36-layer NPU vs CPU Q4_1 parity + 37-site DeliHookBus audit
        print("\n[2/4] Full 36-layer live NPU parity + DeliHookBus audit:", flush=True)
        probe_text = "The capital of China is Beijing."
        hooks = DeliHookBus()
        hooks.add_capture(lambda s: s.sublayer in ("resid_post", "final_norm"), last_token_only=True)
        emb_npu, st_npu = runner.embed([probe_text], use_npu=True, hooks=hooks)
        report["hook_audit"] = {
            "captured_sites": len(hooks.captures),
            "expected_sites": runner.num_layers + 1,
        }
        assert len(hooks.captures) == runner.num_layers + 1, f"Expected {runner.num_layers+1} hooks, got {len(hooks.captures)}"
        if not args.skip_cpu_full:
            emb_cpu, st_cpu = runner.embed([probe_text], use_npu=False)
            full_cos = F.cosine_similarity(emb_npu[0], emb_cpu[0], dim=0).item()
            report["full_forward_parity"] = {
                "embedding_cosine_npu_vs_cpu_q4_1": round(full_cos, 6),
                "npu_s": round(st_npu.elapsed_s, 3),
                "cpu_s": round(st_cpu.elapsed_s, 3),
                "speedup_vs_cpu": round(st_cpu.elapsed_s / max(st_npu.elapsed_s, 1e-6), 2),
                "npu_dispatches": st_npu.npu_dispatches,
            }
            print(
                f"  36-layer NPU vs CPU Q4_1 cosine={full_cos:.6f} | NPU={st_npu.elapsed_s:.2f}s vs CPU={st_cpu.elapsed_s:.2f}s "
                f"({report['full_forward_parity']['speedup_vs_cpu']}x) | hooks={len(hooks.captures)}/{runner.num_layers+1}",
                flush=True,
            )
            assert full_cos > 0.995, f"Low full embedding cosine: {full_cos}"
        else:
            report["full_forward_parity"] = {"npu_s": round(st_npu.elapsed_s, 3), "npu_dispatches": st_npu.npu_dispatches}
            print(f"  36-layer NPU={st_npu.elapsed_s:.2f}s | hooks={len(hooks.captures)}/{runner.num_layers+1}", flush=True)

        # 3. Official Qwen3-Embedding-8B retrieval similarity benchmark (fast_mode=True)
        runner.fast_mode = True
        print("\n[3/4] Official Qwen/Qwen3-Embedding-8B retrieval similarity & Theta LAPE generation:", flush=True)
        queries = [
            format_qwen3_instruct(DEFAULT_RETRIEVAL_INSTRUCT, "What is the capital of China?"),
            format_qwen3_instruct(DEFAULT_RETRIEVAL_INSTRUCT, "Explain gravity"),
        ]
        docs = [
            "The capital of China is Beijing.",
            "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
        ]
        vecs, rst = runner.embed(queries + docs, dimensions=4096, normalize=True, use_npu=True)
        sim = (vecs[:2] @ vecs[2:].T).tolist()
        ref_sim = [[0.7493, 0.0751], [0.0880, 0.6318]]
        max_sim_diff = max(abs(sim[i][j] - ref_sim[i][j]) for i in range(2) for j in range(2))
        report["retrieval_benchmark"] = {
            "similarity_matrix": [[round(x, 4) for x in row] for row in sim],
            "official_bf16_reference": ref_sim,
            "max_abs_diff_vs_bf16_ref": round(max_sim_diff, 4),
            "tokens": rst.total_tokens,
            "elapsed_s": round(rst.elapsed_s, 3),
            "tok_per_sec": round(rst.tok_per_sec, 2),
        }
        print(f"  NPU Q4_K similarity: {report['retrieval_benchmark']['similarity_matrix']} (BF16 ref: {ref_sim}, max_diff={max_sim_diff:.4f})", flush=True)
        assert sim[0][0] > 0.65 and sim[1][1] > 0.55 and sim[0][1] < 0.25 and sim[1][0] < 0.25

        # Theta LAPE generation for a sample PyTorch network (512-dim Matryoshka)
        sample_net = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 10))
        lape_dict, lst = runner.embed_theta_lape(sample_net.state_dict(), dim=512, use_npu=True)
        report["theta_lape_benchmark"] = {
            "num_tensors": len(lape_dict),
            "dim": 512,
            "total_tokens": lst.total_tokens,
            "elapsed_s": round(lst.elapsed_s, 3),
            "tok_per_sec": round(lst.tok_per_sec, 2),
            "all_unit_norm": all(abs(float(v.norm().item()) - 1.0) < 1e-4 for v in lape_dict.values()),
        }
        print(
            f"  Theta LAPE ({len(lape_dict)} tensors, dim=512): {lst.total_tokens} tok in {lst.elapsed_s:.2f}s ({lst.tok_per_sec:.1f} tok/s)",
            flush=True,
        )

        # 4. Packed batch throughput benchmarks (M ~ 256 and M ~ 512 saturated XDNA2 tiles)
        print("\n[4/4] Packed varlen batch throughput benchmarks (0 MiB process GPU VRAM):", flush=True)
        sample_passages = [
            "Attention is all you need: transformer architectures rely on scaled dot-product self-attention across parallel heads.",
            "Weight space learning encodes neural network parameters into compact latent manifolds for optimization and transfer.",
            "AMD Ryzen AI XDNA2 AIE2P tiles accelerate quantized BFP16 matrix multiplication directly from system RAM.",
            "Matryoshka representation learning allows truncating embeddings to 512 dimensions without retraining.",
        ]
        for n_batch in (8, 24):
            texts_b = [sample_passages[i % len(sample_passages)] for i in range(n_batch)]
            c0 = proc.cpu_times()
            embs_b, bst = runner.embed(texts_b, dimensions=4096, normalize=True, pack_max_tokens=512, use_npu=True)
            c1 = proc.cpu_times()
            cpu_c = ((c1.user - c0.user) + (c1.system - c0.system)) / max(bst.elapsed_s, 1e-6)
            rss_gb = proc.memory_info().rss / (1024**3)
            v_now = process_gpu_vram_mib()
            brow = {
                "num_texts": bst.num_texts,
                "total_tokens": bst.total_tokens,
                "packed_chunks": bst.packed_chunks,
                "elapsed_s": round(bst.elapsed_s, 3),
                "tok_per_sec": round(bst.tok_per_sec, 2),
                "texts_per_sec": round(bst.texts_per_sec, 2),
                "cpu_cores": round(cpu_c, 2),
                "rss_gb": round(rss_gb, 2),
                "npu_dispatches": bst.npu_dispatches,
                "process_gpu_vram_mib": v_now,
            }
            report["throughput_benchmarks"].append(brow)
            print(
                f"  N={bst.num_texts:2d} texts ({bst.total_tokens:4d} tok, {bst.packed_chunks} chunk(s)): "
                f"{bst.tok_per_sec:6.1f} tok/s ({bst.texts_per_sec:5.2f} texts/s) | "
                f"CPU={cpu_c:.2f}c | RSS={rss_gb:.2f}GB | VRAM={v_now} MiB",
                flush=True,
            )

        report["process_gpu_vram_after_mib"] = process_gpu_vram_mib()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved Qwen3-Embedding-8B NPU verification -> {args.out}", flush=True)
    finally:
        runner.close()
        backend.close()


if __name__ == "__main__":
    main()
