#!/usr/bin/env python3
"""Live AMD XDNA2 NPU verification & benchmark for Basil-1B / Basil-1B-TSD.

Verifies:
  1. Per-shape live AMD XDNA2 NPU (`mm_rtm2_glu`) vs CPU Q4_1 reference across all 6 Basil-1B shapes
  2. Full 29-step (2 prelude + 5x4 looped core + 7 coda) live NPU vs CPU Q4_1 logit parity
     (with identical deterministic `loop_state_init="noise"` s_0 seed)
  3. Optional full parity against official `basil-upstream` BF16 `BasilModel` on CPU (when `--bf16-dir` given)
  4. DeliHookBus capture audit across prelude, core loops 0..3, coda, and final_norm
  5. Live NPU end-to-end generation & TPS across `stepwise`, `lossless`, `prefix_eb`, `gated_of`,
     and elastic loop depths (`loops=2, 4`) with 0 MiB discrete GPU VRAM.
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "shared" / "xdna2-deli-engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from npu_deli.basil_runner import BasilNPURunner
from npu_deli.deli_hooks import DeliHookBus
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


def gpu_vram_mib() -> Optional[int]:
    """Return this process's discrete GPU VRAM usage in MiB (0 when running purely on AMD XDNA2 NPU)."""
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
    ap = argparse.ArgumentParser(description="Live AMD XDNA2 NPU verification & TPS benchmark for Basil-1B")
    ap.add_argument("--model-dir", type=Path, required=True, help="Path to converted basil-1b-npu checkpoint")
    ap.add_argument("--bf16-dir", type=Path, default=None, help="Optional local BF16 Basil checkpoint for exact FP32/BF16 parity")
    ap.add_argument("--basil-upstream", type=Path, default=None, help="Optional path to Rhine-AI-Lab/basil src/ for upstream parity")
    ap.add_argument("--prompt", type=str, default="Solve for x: 3x^2 - 7x + 2 = 0. Show your steps.")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--modes", nargs="+", default=["stepwise", "lossless", "dag_order", "dag_tree", "prefix_eb", "gated_of", "res"])
    ap.add_argument("--batched-bs", type=int, nargs="*", default=[4, 8], help="Continuous-batching DUO slot counts to benchmark")
    ap.add_argument("--batched-mode", default="eb_t030", help="Continuous-batching DUO mode")
    ap.add_argument("--skip-parity", action="store_true", help="Skip CPU Q4_1 parity checks and run benchmarks directly")
    ap.add_argument("--pmode", default="turbo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "basil_npu_verification.json")
    args = ap.parse_args()

    # Always lock PyTorch/OpenMP to 1 passive thread so host glue never spin-waits or contends with background workloads
    configure_low_cpu_host(1)
    proc = psutil.Process()
    vram0 = gpu_vram_mib()

    print(f"=== Basil-1B AMD XDNA2 NPU Verification ({args.model_dir.name}) ===", flush=True)
    print(f"GPU VRAM before: {vram0} MiB", flush=True)

    t_l0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=args.pmode)
    runner = BasilNPURunner(args.model_dir, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t_l0
    print(f"Loaded Basil-1B on XDNA2 (has_rtm2={backend.has_rtm2}) in {load_s:.2f}s", flush=True)

    report: Dict[str, Any] = {
        "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
        "model": args.model_dir.name,
        "has_rtm2": backend.has_rtm2,
        "pmode": args.pmode,
        "load_s": round(load_s, 3),
        "gpu_vram_before_mib": vram0,
        "shape_parity": [],
        "full_forward_parity": {},
        "hook_audit": {},
        "benchmarks": [],
        "batched_benchmarks": [],
    }

    try:
        # 1. Per-shape live NPU vs CPU Q4_1 parity
        if not args.skip_parity:
            print("\n[1/4] Per-shape live NPU vs CPU Q4_1 parity (M=64, matching B=2 block-32):", flush=True)
            shape_tests = [
                ("attn_qkv", "backbone.layers.0.attn_qkv.weight", 64),
                ("attn_out", "backbone.layers.0.attn_out.weight", 64),
                ("mlp.0", "backbone.layers.0.mlp.0.weight", 64),
                ("mlp.2", "backbone.layers.0.mlp.2.weight", 64),
                ("loop_write.proj", "backbone.loop_write.proj.weight", 64),
                ("lm_head (chunked)", "lm_head.weight", 32),
            ]
            torch.manual_seed(0)
            for label, wname, M in shape_tests:
                N, K = runner.store.manifest["q4_matrices"][wname]["shape"]
                x = (torch.randn(M, K) * 0.4).to(torch.bfloat16)
                t0 = time.perf_counter()
                if wname == "lm_head.weight":
                    _ = runner.store.lm_head(x, use_npu=True)
                    t0 = time.perf_counter()
                    y_npu = runner.store.lm_head(x, use_npu=True).float()
                    dt_ms = (time.perf_counter() - t0) * 1e3
                    y_cpu = runner.store.lm_head(x, use_npu=False).float()
                else:
                    # Warmup ELF compile then time
                    _ = runner.store.linear(x, wname, use_npu=True)
                    t0 = time.perf_counter()
                    y_npu = runner.store.linear(x, wname, use_npu=True).float()
                    dt_ms = (time.perf_counter() - t0) * 1e3
                    y_cpu = runner.store.linear(x, wname, use_npu=False).float()
                cos = F.cosine_similarity(y_npu.reshape(-1), y_cpu.reshape(-1), dim=0).item()
                rel = (y_npu - y_cpu).norm().item() / max(y_cpu.norm().item(), 1e-8)
                row = {"name": label, "shape": [M, K, N], "cos": round(cos, 6), "rel_l2": round(rel, 5), "ms": round(dt_ms, 2)}
                report["shape_parity"].append(row)
                print(f"  {label:18s} ({M}x{K}->{N}): cos={cos:.6f} rel={rel:.5f} {dt_ms:6.2f} ms", flush=True)
                assert cos > 0.997, f"Low NPU parity for {label}: cos={cos}"

            # 2. Full forward pass parity (NPU vs CPU Q4_1 on all 14 physical layers + 29-step 4-loop NPU & DeliHookBus audit)
            print("\n[2/4] Full forward pass parity (all 14 physical layers NPU vs CPU Q4_1 + 29-step 4-loop DeliHookBus):", flush=True)
            prompt_ids = runner.tokenizer.build_prompt(args.prompt, 64, think=True, align_block=runner.block_size)
            p_len = len(prompt_ids)
            x0 = torch.tensor([prompt_ids], dtype=torch.long)

            g_xt = torch.Generator().manual_seed(777)
            xt = torch.randint(0, runner.vocab_size, (1, runner.block_size), dtype=torch.long, generator=g_xt)
            alpha = runner.alpha_t(torch.tensor([[1.0]]))
            s0_noise = torch.randn((1, runner.block_size, runner.hidden_size), dtype=torch.float32, generator=torch.Generator().manual_seed(999)) * (runner.hidden_size ** -0.5)

            cache_l1_n = runner.create_cache(n_loops=1, initial_cap=256)
            cache_l1_c = runner.create_cache(n_loops=1, initial_cap=256)
            t_pfn = time.perf_counter()
            runner.extend_x0_cache(x0, p_len, cache_l1_n, n_loops=1, use_npu=True)
            print(f"  NPU clean prefill (loops=1, {p_len} tok): {(time.perf_counter()-t_pfn)*1e3:.1f} ms", flush=True)
            t_pfc = time.perf_counter()
            runner.extend_x0_cache(x0, p_len, cache_l1_c, n_loops=1, use_npu=False)
            print(f"  CPU Q4_1 clean prefill (loops=1, {p_len} tok): {(time.perf_counter()-t_pfc)*1e3:.1f} ms", flush=True)

            lg_cpu_l1, lat_cpu_l1 = runner.forward_block_logits(
                xt, p_len // runner.block_size, alpha, cache_l1_c, n_loops=1, use_npu=False, loop_init_noise=s0_noise,
            )
            lg_npu_samekv, lat_npu_samekv = runner.forward_block_logits(
                xt, p_len // runner.block_size, alpha, cache_l1_c, n_loops=1, use_npu=True, loop_init_noise=s0_noise,
            )
            logit_cos = F.cosine_similarity(lg_npu_samekv.reshape(-1), lg_cpu_l1.reshape(-1), dim=0).item()
            lat_cos = F.cosine_similarity(lat_npu_samekv.reshape(-1), lat_cpu_l1.reshape(-1), dim=0).item()
            top1_match = int((lg_npu_samekv.argmax(dim=-1) == lg_cpu_l1.argmax(dim=-1)).sum().item())

            cache_npu = runner.create_cache(n_loops=4, initial_cap=256)
            t_pf4 = time.perf_counter()
            runner.extend_x0_cache(x0, p_len, cache_npu, n_loops=4, use_npu=True)
            t_pf4_ms = (time.perf_counter() - t_pf4) * 1e3

            hooks = DeliHookBus()
            hooks.add_capture(lambda s: s.sublayer in ("resid_post", "final_norm"), last_token_only=True)
            st0 = backend.stats()
            t0 = time.perf_counter()
            logits_npu, lat_npu = runner.forward_block_logits(
                xt, p_len // runner.block_size, alpha, cache_npu, n_loops=4, hooks=hooks, use_npu=True, loop_init_noise=s0_noise,
            )
            t_npu_fwd = (time.perf_counter() - t0) * 1e3
            st1 = backend.stats()

            # Verify streaming top1 AND top2 + entropy match exact FP32 logits softmax/entropy on identical backbone output!
            sigma_t = -torch.log(alpha.float().clamp(min=1e-12))
            out_clean, _ = runner.forward_backbone(
                xt, pos_start=p_len, sigma=sigma_t, kv_cache=cache_npu, n_loops=4, use_npu=True, loop_init_noise=s0_noise,
            )
            drawn_s, score_s, ent_s = runner.store.lm_head_top1_entropy(out_clean, use_npu=True)
            id1_2, p1_2, id2_2, p2_2, ent_2 = runner.store.lm_head_top2_entropy(out_clean, use_npu=True)
            logits_clean = runner.store.lm_head(out_clean, use_npu=True)
            probs_exact = F.softmax(logits_clean, dim=-1)
            top2_exact = torch.topk(probs_exact, k=2, dim=-1, largest=True, sorted=True)
            score_exact, drawn_exact = top2_exact.values[..., 0], top2_exact.indices[..., 0]
            ent_exact = -(probs_exact * probs_exact.clamp_min(1e-30).log()).sum(dim=-1)
            assert torch.equal(drawn_s, drawn_exact), "Streaming top1 argmax mismatch vs exact logits!"
            assert torch.equal(id1_2, top2_exact.indices[..., 0]), "Streaming top2 id1 mismatch!"
            assert torch.equal(id2_2, top2_exact.indices[..., 1]), "Streaming top2 id2 mismatch!"
            npu_dispatches_1fwd = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])

            report["full_forward_parity"] = {
                "prompt_tokens": p_len,
                "logit_cosine_npu_vs_cpu_q4_1_all14_layers": round(logit_cos, 6),
                "latent_cosine_npu_vs_cpu_q4_1_all14_layers": round(lat_cos, 6),
                "top1_agreement_32_pos": f"{top1_match}/{runner.block_size}",
                "npu_4loop_prefill_ms": round(t_pf4_ms, 2),
                "npu_4loop_1block_ms": round(t_npu_fwd, 2),
                "npu_dispatches_per_block_fwd": npu_dispatches_1fwd,
                "streaming_entropy_max_abs_err": round(float((ent_s - ent_exact).abs().max().item()), 6),
                "streaming_score_max_abs_err": round(float((score_s - score_exact).abs().max().item()), 6),
                "streaming_top2_p2_max_abs_err": round(float((p2_2 - top2_exact.values[..., 1]).abs().max().item()), 6),
            }
            report["hook_audit"] = {
                "captured_sites": len(hooks.captures),
                "expected_sites": 30,  # 29 blocks resid_post + 1 final_norm
            }
            print(
                f"  All-14-layer NPU vs CPU Q4_1: logit_cos={logit_cos:.6f}, latent_cos={lat_cos:.6f}, top1={top1_match}/32\n"
                f"  29-step (4-loop) NPU: prefill={t_pf4_ms:.1f}ms, 1-block={t_npu_fwd:.1f}ms ({npu_dispatches_1fwd} NPU dispatches), "
                f"hooks={len(hooks.captures)}/30, ent_err={report['full_forward_parity']['streaming_entropy_max_abs_err']:.6f}, "
                f"top2_p2_err={report['full_forward_parity']['streaming_top2_p2_max_abs_err']:.6f}",
                flush=True,
            )
            assert logit_cos > 0.995, f"Unexpectedly low NPU logit cosine: {logit_cos}"
            assert len(hooks.captures) == 30, f"Expected 30 hook captures, got {len(hooks.captures)}"
        else:
            print("\n[1-2/4] Skipping CPU parity checks (--skip-parity).", flush=True)

        # 3. Optional exact parity vs official Rhine-AI-Lab/basil BF16 model on CPU
        if args.bf16_dir is not None and args.basil_upstream is not None:
            print("\n[3/4] Official Rhine-AI-Lab/basil BF16 PyTorch parity check:", flush=True)
            sys.path.insert(0, str(args.basil_upstream))
            from basil_infer.model import load_basil_checkpoint, X0KVCache
            inf = load_basil_checkpoint(args.bf16_dir, device="cpu")
            # Compare one single block pass with identical s_0 noise (patch torch.randn_like momentarily via manual_seed)
            torch.manual_seed(555)
            pos_t = torch.arange(0, p_len, dtype=torch.long).unsqueeze(0)
            rows = torch.arange(0, p_len)
            mask = ((rows[:, None] // runner.block_size) >= (rows[None, :] // runner.block_size))[None, None]
            bb = inf.model.backbone
            with torch.no_grad():
                h_ref = bb.tok_embeddings(x0)
                c0 = bb.conditioning(torch.zeros((1, 1), dtype=torch.bfloat16)).expand(1, p_len, -1)
                torch.manual_seed(1234)
                out_ref, kvs_ref = bb(h_ref, pos_t, c0, mask, collect_kvs=True)
                lg_ref = inf.model.output(out_ref).float()

            cache_ref_cmp = runner.create_cache(n_loops=4, initial_cap=512)
            out_q4, _ = runner.forward_backbone(
                x0, pos_start=0, sigma=0.0, kv_cache=cache_ref_cmp, write_kv_range=(0, p_len),
                attn_mask=mask, n_loops=4, use_npu=True,
                noise_generator=torch.Generator().manual_seed(1234),
            )
            lg_q4_npu = runner.store.lm_head(out_q4, use_npu=True).float()
            bf16_cos = F.cosine_similarity(lg_q4_npu.reshape(-1), lg_ref.reshape(-1), dim=0).item()
            bf16_top1 = int((lg_q4_npu.argmax(dim=-1) == lg_ref.argmax(dim=-1)).sum().item())
            report["full_forward_parity"]["logit_cosine_npu_vs_official_bf16"] = round(bf16_cos, 6)
            report["full_forward_parity"]["top1_agreement_vs_official_bf16"] = f"{bf16_top1}/{p_len}"
            print(f"  NPU Q4_K vs Official BF16 BasilModel: logit_cos={bf16_cos:.6f}, top1={bf16_top1}/{p_len}", flush=True)
            del inf
        else:
            print("\n[3/4] Skipping official BF16 comparison (--bf16-dir not passed).", flush=True)

        # 4. Switch to fast_mode=True and benchmark live NPU generation!
        print(f"\n[4/4] Live AMD XDNA2 NPU generation benchmarks (max_tokens={args.max_tokens}):", flush=True)
        runner.fast_mode = True
        for mode in args.modes:
            for loops in ([4] if mode != "gated_of" else [4, 2]):
                st_b = backend.stats()
                c0 = proc.cpu_times()
                v0 = gpu_vram_mib()
                text, gstats = runner.generate(
                    args.prompt,
                    mode=mode,
                    max_new_tokens=args.max_tokens,
                    think=True,
                    n_loops=loops,
                    seed=args.seed,
                )
                c1 = proc.cpu_times()
                v1 = gpu_vram_mib()
                st_a = backend.stats()
                cpu_cores = ((c1.user - c0.user) + (c1.system - c0.system)) / max(gstats.elapsed_s, 1e-6)
                rss_gb = proc.memory_info().rss / (1024**3)
                npu_ops = (st_a["mm_calls"] - st_b["mm_calls"]) + (st_a["dequant_calls"] - st_b["dequant_calls"])
                row = {
                    "mode": mode,
                    "loops": loops,
                    "tokens": gstats.tokens,
                    "forward_passes": gstats.forward_passes,
                    "tpf": round(gstats.tpf, 2),
                    "prefill_s": round(gstats.prefill_s, 3),
                    "decode_s": round(gstats.decode_s, 3),
                    "elapsed_s": round(gstats.elapsed_s, 3),
                    "decode_tps": round(gstats.decode_tps, 2),
                    "e2e_tps": round(gstats.tps, 2),
                    "cpu_cores": round(cpu_cores, 2),
                    "rss_gb": round(rss_gb, 2),
                    "npu_dispatches": npu_ops,
                    "gpu_vram_delta_mib": (v1 - v0) if (v0 is not None and v1 is not None) else None,
                    "sample": text.replace("\n", " ")[:180],
                }
                if mode in ("dag_order", "dag_tree"):
                    row["dag_hits"] = {
                        "spine": gstats.spine_hits,
                        "order_dag": gstats.order_dag_hits,
                        "recombine": gstats.order_recombine_hits,
                        "token_branch": gstats.token_branch_hits,
                    }
                elif mode == "res":
                    row["res_commits"] = gstats.res_commits
                    row["res_revisions"] = gstats.res_revisions
                report["benchmarks"].append(row)
                print(
                    f"  mode={mode:10s} loops={loops} | {gstats.tokens:3d} tok in {gstats.elapsed_s:5.2f}s | "
                    f"decode={gstats.decode_tps:6.2f} tok/s (e2e={gstats.tps:5.2f}, TPF={gstats.tpf:.2f}, fwds={gstats.forward_passes}) | "
                    f"CPU={cpu_cores:.2f}c | RSS={rss_gb:.2f}GB | VRAM_delta={row['gpu_vram_delta_mib']}",
                    flush=True,
                )
                print(f"    sample: {row['sample']}", flush=True)

        if args.batched_bs:
            print(f"\n[5/5] Continuous Batched DUO Block-Diffusion benchmarks (mode={args.batched_mode}, max_tokens={args.max_tokens}):", flush=True)
            for bs in args.batched_bs:
                st_b = backend.stats()
                c0 = proc.cpu_times()
                v0 = gpu_vram_mib()
                b_prompts = [args.prompt] * bs
                texts, bstats = runner.generate_batched(
                    b_prompts,
                    max_new_tokens=args.max_tokens,
                    mode=args.batched_mode,
                    bs=bs,
                    n_loops=4,
                    think=True,
                    seed=args.seed,
                )
                c1 = proc.cpu_times()
                v1 = gpu_vram_mib()
                st_a = backend.stats()
                cpu_cores = ((c1.user - c0.user) + (c1.system - c0.system)) / max(bstats.elapsed_s, 1e-6)
                rss_gb = proc.memory_info().rss / (1024**3)
                npu_ops = (st_a["mm_calls"] - st_b["mm_calls"]) + (st_a["dequant_calls"] - st_b["dequant_calls"])
                brow = {
                    "bs": bstats.bs,
                    "mode": bstats.mode,
                    "loops": 4,
                    "n_prompts": bstats.n_prompts,
                    "total_tokens": bstats.total_tokens,
                    "forward_passes": bstats.forward_passes,
                    "tpf": round(bstats.tpf, 2),
                    "elapsed_s": round(bstats.elapsed_s, 3),
                    "sys_tps": round(bstats.sys_tps, 2),
                    "steady_sys_tps": round(bstats.steady_sys_tps, 2),
                    "per_req_tps": round(bstats.per_req_tps, 2),
                    "cpu_cores": round(cpu_cores, 2),
                    "rss_gb": round(rss_gb, 2),
                    "npu_dispatches": npu_ops,
                    "gpu_vram_delta_mib": (v1 - v0) if (v0 is not None and v1 is not None) else None,
                    "sample": texts[0].replace("\n", " ")[:180] if texts else "",
                }
                report["batched_benchmarks"].append(brow)
                print(
                    f"  bs={bstats.bs:2d} ({bstats.mode}) | {bstats.total_tokens:4d} tok in {bstats.elapsed_s:5.2f}s | "
                    f"sys={bstats.sys_tps:6.2f} tok/s (steady={bstats.steady_sys_tps:6.2f}, {bstats.per_req_tps:.2f}/req, TPF={bstats.tpf:.2f}) | "
                    f"CPU={cpu_cores:.2f}c | RSS={rss_gb:.2f}GB | VRAM_delta={brow['gpu_vram_delta_mib']}",
                    flush=True,
                )
                print(f"    sample[0]: {brow['sample']}", flush=True)

        vram1 = gpu_vram_mib()
        report["gpu_vram_after_mib"] = vram1
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved Basil-1B NPU verification report -> {args.out}", flush=True)
    finally:
        runner.close()
        backend.close()


if __name__ == "__main__":
    main()
