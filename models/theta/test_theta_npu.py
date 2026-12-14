#!/usr/bin/env python3
"""Live AMD XDNA2 NPU verification & benchmark for Theta (200M / 1B / 3B) + optional Qwen3-Embedding-8B LAPE.

Verifies:
  1. Per-shape live AMD XDNA2 NPU (`mm_rtm2_glu`) vs CPU Q4_1 parity across Theta shapes
     (lape_proj, pos_mix, c_attn, c_proj, mlp.c_fc, mlp.c_proj at M=512 exact AIE2P tile!)
  2. Full Encoder + Decoder live NPU vs CPU Q4_1 parity on a 2048-token PyTorch weight window
  3. DeliHookBus capture audit across all encoder + decoder layers + final norm
  4. End-to-end PyTorch network roundtrip (MLP + CNN):
     - Optional live Qwen3-Embedding-8B NPU LAPE + description conditioning on the same XDNA2 NPU
     - Latent & reconstructed weight fidelity, forward-pass output cosine, and window throughput
     - 0 MiB process GPU VRAM!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "shared" / "xdna2-deli-engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from npu_deli.deli_hooks import DeliHookBus
from npu_deli.qwen3_embed_runner import Qwen3EmbeddingNPURunner
from npu_deli.theta_runner import ThetaNPURunner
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
    ap = argparse.ArgumentParser(description="Live AMD XDNA2 NPU verification for Theta (200M / 1B / 3B)")
    ap.add_argument("--model-dir", type=Path, required=True, help="Converted theta-*-npu checkpoint folder")
    ap.add_argument("--qwen-embed-dir", type=Path, default=None, help="Optional Qwen3-Embedding-8B NPU dir for live local LAPE + description")
    ap.add_argument("--pmode", default="turbo")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "theta_npu_verification.json")
    args = ap.parse_args()

    configure_low_cpu_host(1)
    proc = psutil.Process()
    vram0 = process_gpu_vram_mib()

    print(f"=== Theta AMD XDNA2 NPU Verification ({args.model_dir.name}) ===", flush=True)
    t_l0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=args.pmode)
    runner = ThetaNPURunner(args.model_dir, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t_l0
    print(
        f"Loaded {args.model_dir.name} (d_model={runner.d_model}, layers={runner.num_layers} enc + {runner.num_layers} dec, "
        f"has_rtm2={backend.has_rtm2}) in {load_s:.2f}s | RSS={proc.memory_info().rss / (1024**3):.2f} GB | VRAM={vram0} MiB",
        flush=True,
    )

    report: Dict[str, Any] = {
        "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
        "model": args.model_dir.name,
        "d_model": runner.d_model,
        "num_layers_per_stack": runner.num_layers,
        "n_head": runner.n_head,
        "has_rtm2": backend.has_rtm2,
        "pmode": args.pmode,
        "load_s": round(load_s, 3),
        "process_gpu_vram_before_mib": vram0,
        "shape_parity": [],
        "full_window_parity": {},
        "hook_audit": {},
        "roundtrip_benchmark": {},
    }

    try:
        # 1. Per-shape live NPU vs CPU Q4_1 parity at M=512 (exact Theta 2048-token tile slice!)
        print("\n[1/4] Per-shape live NPU vs CPU Q4_1 parity (M=512 exact AIE2P tile):", flush=True)
        shape_tests = [
            ("lape_proj", runner._enc_lape_w_name),
            ("pos_mix", runner._enc_mix_w_name),
            ("c_attn", runner._enc_layers[0]["c_attn"]),
            ("c_proj", runner._enc_layers[0]["c_proj"]),
            ("mlp.c_fc", runner._enc_layers[0]["mlp_fc"]),
            ("mlp.c_proj", runner._enc_layers[0]["mlp_proj"]),
        ]
        torch.manual_seed(0)
        for label, wname in shape_tests:
            N, K = runner.store.manifest["q4_matrices"][wname]["shape"]
            x = (torch.randn(512, K) * 0.3).to(torch.bfloat16)
            _ = runner.store.linear(x, wname, use_npu=True)
            t0 = time.perf_counter()
            y_npu = runner.store.linear(x, wname, use_npu=True).float()
            dt_ms = (time.perf_counter() - t0) * 1e3
            y_cpu = runner.store.linear(x, wname, use_npu=False).float()
            cos = F.cosine_similarity(y_npu.reshape(-1), y_cpu.reshape(-1), dim=0).item()
            rel = (y_npu - y_cpu).norm().item() / max(y_cpu.norm().item(), 1e-8)
            row = {"name": label, "shape": [512, K, N], "cos": round(cos, 6), "rel_l2": round(rel, 5), "ms": round(dt_ms, 2)}
            report["shape_parity"].append(row)
            print(f"  {label:12s} (512x{K:4d}->{N:5d}): cos={cos:.6f} rel={rel:.5f} {dt_ms:6.2f} ms", flush=True)
            assert cos > 0.997, f"Low NPU parity for {label}: cos={cos}"

        # 2. Build a real PyTorch test network (MLP) & LAPE vectors (either Qwen3-Embedding-8B NPU or deterministic unit vectors)
        torch.manual_seed(42)
        test_net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        ).eval()
        sd = test_net.state_dict()
        desc_text = "A 3-layer MLP classifier mapping 64 features to 10 output classes."
        lape_source = "synthetic_unit_norm"
        lape_dict: Dict[str, torch.Tensor]
        desc_vec: Optional[torch.Tensor] = None

        if args.qwen_embed_dir is not None:
            print(f"\n[2/4] Generating LIVE LAPE & description embeddings via Qwen3-Embedding-8B on AMD XDNA2 ({args.qwen_embed_dir.name}):", flush=True)
            qwen = Qwen3EmbeddingNPURunner(args.qwen_embed_dir, backend=backend, use_npu=True, fast_mode=True)
            try:
                lape_dict, lst = qwen.embed_theta_lape(sd, dim=512, use_npu=True)
                desc_vec, dst = qwen.embed_theta_description(desc_text, dim=512, use_npu=True)
                lape_source = f"qwen3_embed_8b_npu (stream_layers={qwen.stream_layers})"
                report["qwen3_lape_live"] = {
                    "num_tensors": len(lape_dict),
                    "lape_s": round(lst.elapsed_s, 3),
                    "lape_tok_per_sec": round(lst.tok_per_sec, 2),
                    "desc_s": round(dst.elapsed_s, 3),
                }
                print(
                    f"  Generated {len(lape_dict)} LAPE vectors in {lst.elapsed_s:.2f}s ({lst.tok_per_sec:.1f} tok/s) "
                    f"+ description in {dst.elapsed_s:.2f}s on XDNA2!",
                    flush=True,
                )
            finally:
                qwen.close()
        else:
            print("\n[2/4] Using deterministic normalized 512-dim LAPE vectors (--qwen-embed-dir not passed):", flush=True)
            g = torch.Generator().manual_seed(123)
            lape_dict = {
                k: F.normalize(torch.randn(512, generator=g), dim=0)
                for k, v in sd.items()
                if torch.is_tensor(v) and v.is_floating_point() and v.numel()
            }

        # 3. Full Encoder + Decoder live NPU vs CPU Q4_1 parity + DeliHookBus audit
        print("\n[3/4] Full 2048-token window Encoder + Decoder NPU vs CPU Q4_1 parity + DeliHookBus audit:", flush=True)
        hooks = DeliHookBus()
        hooks.add_capture(lambda s: s.sublayer in ("resid_post", "final_norm"), last_token_only=True)
        enc_npu = runner.encode_model(test_net, lape=lape_dict, use_npu=True, hooks=hooks)
        dec_npu = runner.decode_model(enc_npu, lape=lape_dict, description=desc_vec, use_npu=True, hooks=hooks)
        expected_hooks = 2 * runner.num_layers + 1
        report["hook_audit"] = {"captured_sites": len(hooks.captures), "expected_sites": expected_hooks}
        assert len(hooks.captures) == expected_hooks, f"Expected {expected_hooks} hooks, got {len(hooks.captures)}"

        enc_cpu = runner.encode_model(test_net, lape=lape_dict, use_npu=False)
        dec_cpu = runner.decode_model(enc_cpu, lape=lape_dict, description=desc_vec, use_npu=False)

        from npu_deli.theta_runner import make_theta_windows
        win_ref = make_theta_windows(sd, runner.tokenizer, window_size=runner.window_size)
        valid_tok_mask = torch.stack([w.mask.any(dim=-1) for w in win_ref], dim=0)  # [N_win, 2048]
        lat_n_3d = torch.stack(enc_npu.latents)
        lat_c_3d = torch.stack(enc_cpu.latents)
        lat_cos_valid = F.cosine_similarity(lat_n_3d[valid_tok_mask].reshape(-1), lat_c_3d[valid_tok_mask].reshape(-1), dim=0).item()
        lat_cos = F.cosine_similarity(lat_n_3d.reshape(-1), lat_c_3d.reshape(-1), dim=0).item()

        w_n = torch.cat([dec_npu.state_dict[k].float().reshape(-1) for k in sd])
        w_c = torch.cat([dec_cpu.state_dict[k].float().reshape(-1) for k in sd])
        w_orig = torch.cat([sd[k].float().reshape(-1) for k in sd])
        dec_cos_npu_vs_cpu = F.cosine_similarity(w_n, w_c, dim=0).item()
        recon_cos_vs_orig = F.cosine_similarity(w_n, w_orig, dim=0).item()

        report["full_window_parity"] = {
            "lape_source": lape_source,
            "num_windows": len(enc_npu.latents),
            "tokens_per_window": runner.window_size,
            "valid_weight_tokens": int(valid_tok_mask.sum().item()),
            "encoder_latent_cosine_valid_tokens_npu_vs_cpu_q4_1": round(lat_cos_valid, 6),
            "encoder_latent_cosine_all_2048_npu_vs_cpu_q4_1": round(lat_cos, 6),
            "decoder_weight_cosine_npu_vs_cpu_q4_1": round(dec_cos_npu_vs_cpu, 6),
            "reconstructed_weight_cosine_vs_original": round(recon_cos_vs_orig, 6),
            "encode_npu_s": round(enc_npu.elapsed_s, 3),
            "encode_cpu_s": round(enc_cpu.elapsed_s, 3),
            "decode_npu_s": round(dec_npu.elapsed_s, 3),
            "decode_cpu_s": round(dec_cpu.elapsed_s, 3),
            "speedup_vs_cpu": round((enc_cpu.elapsed_s + dec_cpu.elapsed_s) / max(enc_npu.elapsed_s + dec_npu.elapsed_s, 1e-6), 2),
        }
        print(
            f"  Valid-tok latent cos={lat_cos_valid:.6f} (all-2048={lat_cos:.6f}) | "
            f"Decoded weight cos (NPU vs CPU Q4_1)={dec_cos_npu_vs_cpu:.6f} | Recon vs orig={recon_cos_vs_orig:.4f}\n"
            f"  Encode: {enc_npu.elapsed_s:.2f}s NPU vs {enc_cpu.elapsed_s:.2f}s CPU | "
            f"Decode: {dec_npu.elapsed_s:.2f}s NPU vs {dec_cpu.elapsed_s:.2f}s CPU "
            f"({report['full_window_parity']['speedup_vs_cpu']}x) | hooks={len(hooks.captures)}/{expected_hooks}",
            flush=True,
        )
        assert lat_cos_valid > 0.985, f"Low valid-token encoder latent cosine: {lat_cos_valid}"
        assert dec_cos_npu_vs_cpu > 0.985, f"Low decoder weight cosine: {dec_cos_npu_vs_cpu}"

        # 4. Fast-mode roundtrip throughput benchmark (0 MiB process GPU VRAM)
        print("\n[4/4] Fast-mode live XDNA2 roundtrip benchmark (2048 weight tokens = 524,288 scalar params/window):", flush=True)
        runner.fast_mode = True
        c0 = proc.cpu_times()
        enc_f = runner.encode_model(test_net, lape=lape_dict, use_npu=True)
        dec_f = runner.decode_model(enc_f, lape=lape_dict, description=desc_vec, use_npu=True)
        c1 = proc.cpu_times()
        tot_s = enc_f.elapsed_s + dec_f.elapsed_s
        cpu_c = ((c1.user - c0.user) + (c1.system - c0.system)) / max(tot_s, 1e-6)
        rss_gb = proc.memory_info().rss / (1024**3)
        v_now = process_gpu_vram_mib()
        n_win = len(enc_f.latents)
        tot_tok = n_win * runner.window_size

        # Verify reconstructed model loads cleanly and runs forward pass!
        recon_net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)).eval()
        recon_net.load_state_dict(dec_f.state_dict, strict=True)
        x_probe = torch.randn(8, 64)
        with torch.no_grad():
            y_orig = test_net(x_probe)
            y_recon = recon_net(x_probe)
        fn_cos = F.cosine_similarity(y_orig.reshape(-1), y_recon.reshape(-1), dim=0).item()

        report["roundtrip_benchmark"] = {
            "num_windows": n_win,
            "weight_tokens": tot_tok,
            "encode_s": round(enc_f.elapsed_s, 3),
            "decode_s": round(dec_f.elapsed_s, 3),
            "roundtrip_s": round(tot_s, 3),
            "encode_tok_per_sec": round(tot_tok / max(enc_f.elapsed_s, 1e-6), 1),
            "decode_tok_per_sec": round(tot_tok / max(dec_f.elapsed_s, 1e-6), 1),
            "encode_npu_dispatches": enc_f.npu_dispatches,
            "decode_npu_dispatches": dec_f.npu_dispatches,
            "functional_output_cosine": round(fn_cos, 4),
            "cpu_cores": round(cpu_c, 2),
            "rss_gb": round(rss_gb, 2),
            "process_gpu_vram_mib": v_now,
        }
        print(
            f"  Encode: {enc_f.elapsed_s:.2f}s ({report['roundtrip_benchmark']['encode_tok_per_sec']} weight-tok/s, {enc_f.npu_dispatches} NPU ops)\n"
            f"  Decode: {dec_f.elapsed_s:.2f}s ({report['roundtrip_benchmark']['decode_tok_per_sec']} weight-tok/s, {dec_f.npu_dispatches} NPU ops)\n"
            f"  CPU={cpu_c:.2f}c | RSS={rss_gb:.2f}GB | VRAM={v_now} MiB | functional_output_cos={fn_cos:.4f}",
            flush=True,
        )

        report["process_gpu_vram_after_mib"] = process_gpu_vram_mib()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved Theta NPU verification -> {args.out}", flush=True)
    finally:
        runner.close()
        backend.close()


if __name__ == "__main__":
    main()
