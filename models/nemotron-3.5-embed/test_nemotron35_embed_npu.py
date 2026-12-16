"""Live AMD Ryzen AI XDNA2 NPU verification & multimodal benchmark for Nemotron 3.5 Embed (1B / 8B)."""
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
from PIL import Image, ImageDraw

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.nemotron35_embed_runner import Nemotron35EmbedNPURunner, load_pil_image
from npu_deli.xdna2_backend import Xdna2DeliBackend


NEMO_IMAGE_URL = "https://docs.nvidia.com/nemo-framework/user-guide/24.07/_images/nemo-llm-mm-stack.png"
NEMO_QUERY = "What is NVIDIA NeMo Framework?"
NEMO_TEXT = "NeMo Framework offers comprehensive functionalities for developing both LLMs and Multimodal Models."
BIOLOGY_TEXT = "A biological foundation model designed to analyze and generate DNA, RNA, and protein sequences."
OFFICIAL_1B_BF16_REF = {
    "nemo_image_text": 0.521734,
    "nemo_text": 0.457723,
    "nemo_image": 0.509049,
    "biology_text": 0.112573,
}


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


def _make_synthetic_doc_image() -> Image.Image:
    """Fallback synthetic chart/document image if offline."""
    img = Image.new("RGB", (336, 224), color=(250, 250, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 316, 204], outline=(30, 120, 40), width=4)
    d.rectangle([40, 110, 90, 185], fill=(118, 185, 0))
    d.rectangle([115, 70, 165, 185], fill=(40, 110, 200))
    d.rectangle([190, 45, 240, 185], fill=(200, 90, 40))
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description="Live AMD XDNA2 NPU verification for Nemotron 3.5 Embed (1B / 8B)")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--stream-layers", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    proc = psutil.Process(os.getpid())
    vram_before = process_gpu_vram_mib()
    print(f"=== Nemotron 3.5 Embed AMD XDNA2 NPU Verification ({args.model_dir.name}) ===", flush=True)

    t0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    runner = Nemotron35EmbedNPURunner(
        args.model_dir,
        backend=backend,
        use_npu=True,
        fast_mode=True,
        stream_layers=True if args.stream_layers else None,
    )
    load_s = time.perf_counter() - t0
    rss_load = proc.memory_info().rss / (1024**3)
    print(
        f"Loaded {args.model_dir.name} (lm={runner.num_layers}L D={runner.hidden_size}, "
        f"vis={runner.vis_layers}L Dv={runner.vis_hidden}, stream={runner.stream_layers}, "
        f"has_rtm2={backend.has_rtm2}) in {load_s:.2f}s | RSS={rss_load:.2f} GB | VRAM={vram_before} MiB",
        flush=True,
    )

    report: dict = {
        "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
        "model": args.model_dir.name,
        "num_text_layers": runner.num_layers,
        "hidden_size": runner.hidden_size,
        "num_vision_layers": runner.vis_layers,
        "vision_hidden_size": runner.vis_hidden,
        "is_causal": runner.is_causal,
        "stream_layers": runner.stream_layers,
        "has_rtm2": bool(backend.has_rtm2),
        "pmode": "turbo",
        "load_s": round(load_s, 3),
        "process_gpu_vram_before_mib": vram_before,
        "shape_parity": [],
    }

    try:
        # 1. Per-shape live XDNA2 vs CPU Q4_1 parity across vision, projector, and text backbone
        print("\n[1/4] Per-shape live NPU vs CPU Q4_1 parity (M=64):", flush=True)
        torch.manual_seed(42)
        shapes_to_test = [
            ("lm_qkv_fused", "language_model.layers.0.self_attn.q_proj.weight", "lm.0.qkv", runner.hidden_size, "qkv_lm"),
            ("lm_o_proj", "language_model.layers.0.self_attn.o_proj.weight", None, runner.q_dim, "lin"),
            ("lm_swiglu_fused", "language_model.layers.0.mlp.gate_proj.weight", "lm.0.glu", runner.hidden_size, "glu_lm"),
            ("lm_down_proj", "language_model.layers.0.mlp.down_proj.weight", None, runner.intermediate_size, "lin"),
        ]
        if runner.has_vision:
            shapes_to_test = [
                ("vis_qkv_fused", "vision_tower.transformer.layers.0.attention.q_proj.weight", "vis.0.qkv", runner.vis_hidden, "qkv_vis"),
                ("vis_o_proj", "vision_tower.transformer.layers.0.attention.o_proj.weight", None, runner.vis_hidden, "lin"),
                ("vis_swiglu_fused", "vision_tower.transformer.layers.0.feed_forward.gate_proj.weight", "vis.0.glu", runner.vis_hidden, "glu_vis"),
                ("vis_down_proj", "vision_tower.transformer.layers.0.feed_forward.down_proj.weight", None, runner.vis_intermediate, "lin"),
                ("mm_patch_merger", "multi_modal_projector.patch_merger.merging_layer.weight", None, runner.vis_hidden * runner.spatial_merge_size**2, "lin"),
                ("mm_linear_1", "multi_modal_projector.linear_1.weight", None, runner.vis_hidden, "lin"),
                ("mm_linear_2", "multi_modal_projector.linear_2.weight", None, runner.hidden_size, "lin"),
            ] + shapes_to_test

        for label, wname, fkey, K, kind in shapes_to_test:
            x = torch.randn(64, K, dtype=torch.float32) * 0.5
            if kind == "qkv_lm":
                qkv_names = [f"language_model.layers.0.self_attn.{p}_proj.weight" for p in ("q", "k", "v")]
                _ = runner._linear_qkv(qkv_names, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = torch.cat(runner._linear_qkv(qkv_names, x, use_npu=True), dim=-1)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = torch.cat(runner._linear_qkv(qkv_names, x, use_npu=False), dim=-1)
            elif kind == "qkv_vis":
                qkv_names = [f"vision_tower.transformer.layers.0.attention.{p}_proj.weight" for p in ("q", "k", "v")]
                _ = runner._linear_qkv(qkv_names, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = torch.cat(runner._linear_qkv(qkv_names, x, use_npu=True), dim=-1)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = torch.cat(runner._linear_qkv(qkv_names, x, use_npu=False), dim=-1)
            elif kind == "glu_lm":
                g, u = "language_model.layers.0.mlp.gate_proj.weight", "language_model.layers.0.mlp.up_proj.weight"
                _ = runner._swiglu(g, u, x, use_npu=True)
                ts = time.perf_counter()
                y_npu = runner._swiglu(g, u, x, use_npu=True)
                ms = (time.perf_counter() - ts) * 1000.0
                y_cpu = runner._swiglu(g, u, x, use_npu=False)
            elif kind == "glu_vis":
                g, u = "vision_tower.transformer.layers.0.feed_forward.gate_proj.weight", "vision_tower.transformer.layers.0.feed_forward.up_proj.weight"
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
            print(f"  {label:16s} (64x{K:5d}->{N_out:5d}): cos={cos:.6f}  {ms:6.2f} ms", flush=True)
            assert cos > 0.998, f"Low NPU cosine for {label}: {cos}"

        # 2. Full end-to-end NPU vs CPU Q4_1 parity (text + multimodal image+text) + DeliHookBus audit
        print("\n[2/4] Full end-to-end NPU vs CPU Q4_1 parity + DeliHookBus audit:", flush=True)
        hooks = DeliHookBus()
        hooks.add_capture(
            lambda s: s.sublayer in ("resid_post", "final_norm", "vision_resid_post", "mm_projector_out"),
            last_token_only=True,
        )

        runner.fast_mode = False
        small_img = _make_synthetic_doc_image()
        parity_item = {"text": NEMO_TEXT, "image": small_img} if runner.has_vision else NEMO_TEXT
        v_npu, st_npu = runner.embed([parity_item], prefix="passage:", use_npu=True, hooks=hooks)
        v_cpu, st_cpu = runner.embed([parity_item], prefix="passage:", use_npu=False)
        runner.fast_mode = True

        full_cos = F.cosine_similarity(v_npu[0], v_cpu[0], dim=0).item()
        expected_hooks = (runner.num_layers + 1) + ((runner.vis_layers + 1) if runner.has_vision else 0)
        speedup = st_cpu.elapsed_s / max(st_npu.elapsed_s, 1e-6)
        report["full_forward_parity"] = {
            "multimodal": runner.has_vision,
            "tokens": st_npu.total_tokens,
            "vision_patches": st_npu.vision_patches,
            "embedding_cosine_npu_vs_cpu_q4_1": round(full_cos, 6),
            "npu_s": round(st_npu.elapsed_s, 3),
            "cpu_s": round(st_cpu.elapsed_s, 3),
            "speedup_vs_cpu": round(speedup, 2),
            "npu_dispatches": st_npu.npu_dispatches,
        }
        report["hook_audit"] = {"captured_sites": len(hooks.captures), "expected_sites": expected_hooks}
        print(
            f"  Full {'multimodal' if runner.has_vision else 'text'} cos={full_cos:.6f} | "
            f"{st_npu.elapsed_s:.2f}s NPU vs {st_cpu.elapsed_s:.2f}s CPU ({speedup:.1f}x) | "
            f"hooks={len(hooks.captures)}/{expected_hooks} | dispatches={st_npu.npu_dispatches}",
            flush=True,
        )
        assert full_cos > 0.990, f"Low end-to-end cosine: {full_cos}"
        assert len(hooks.captures) == expected_hooks, f"Hook mismatch: {len(hooks.captures)} vs {expected_hooks}"

        # 3. Official NVIDIA NeMo multimodal retrieval benchmark
        print("\n[3/4] Official NVIDIA NeMo multimodal retrieval benchmark (text + image + image-text):", flush=True)
        try:
            nemo_img = load_pil_image(NEMO_IMAGE_URL)
            img_source = "official_nvidia_nemo_png"
        except Exception as e:
            print(f"  (offline fallback image: {e})", flush=True)
            nemo_img = small_img
            img_source = "synthetic_fallback"

        q_vec, q_st = runner.embed_queries([NEMO_QUERY])
        if runner.has_vision:
            docs = [
                {"text": NEMO_TEXT, "image": nemo_img},
                NEMO_TEXT,
                {"image": nemo_img},
                BIOLOGY_TEXT,
            ]
            doc_names = ["nemo_image_text", "nemo_text", "nemo_image", "biology_text"]
        else:
            docs = [NEMO_TEXT, BIOLOGY_TEXT]
            doc_names = ["nemo_text", "biology_text"]

        d_vecs, d_st = runner.embed_documents(docs)
        scores = (q_vec @ d_vecs.T)[0].tolist()
        score_map = {n: round(s, 4) for n, s in zip(doc_names, scores)}
        max_diff_1b = None
        if runner.has_vision and img_source == "official_nvidia_nemo_png" and runner.hidden_size == 2048:
            diffs = [abs(score_map[k] - OFFICIAL_1B_BF16_REF[k]) for k in doc_names]
            max_diff_1b = round(max(diffs), 4)

        report["official_multimodal_retrieval"] = {
            "image_source": img_source,
            "image_size_orig": list(nemo_img.size) if runner.has_vision else None,
            "scores": score_map,
            "official_1b_bf16_ref": OFFICIAL_1B_BF16_REF if runner.hidden_size == 2048 else None,
            "max_abs_diff_vs_1b_bf16_ref": max_diff_1b,
            "query_s": round(q_st.elapsed_s, 3),
            "docs_s": round(d_st.elapsed_s, 3),
            "docs_vision_s": round(d_st.vision_s, 3),
            "docs_text_s": round(d_st.text_s, 3),
            "docs_total_tokens": d_st.total_tokens,
            "docs_vision_patches": d_st.vision_patches,
        }
        print(f"  Scores ({img_source}): {score_map}", flush=True)
        if max_diff_1b is not None:
            print(f"  Official 1B BF16 ref: {OFFICIAL_1B_BF16_REF} (max_diff={max_diff_1b:.4f})", flush=True)
        print(
            f"  Timing: query={q_st.elapsed_s:.2f}s, docs={d_st.elapsed_s:.2f}s "
            f"(vision={d_st.vision_s:.2f}s [{d_st.vision_patches} patches], text={d_st.text_s:.2f}s [{d_st.total_tokens} tok])",
            flush=True,
        )
        assert score_map["nemo_text"] > score_map["biology_text"] + 0.20, f"Retrieval separation failed: {score_map}"
        if runner.has_vision and img_source == "official_nvidia_nemo_png":
            assert score_map["nemo_image_text"] > score_map["biology_text"] + 0.25
            assert score_map["nemo_image"] > score_map["biology_text"] + 0.20

        # 4. Packed varlen text throughput benchmark (0 MiB GPU VRAM, < 1 CPU core)
        print("\n[4/4] Packed varlen text throughput benchmark (0 MiB GPU VRAM):", flush=True)
        base_texts = [
            "AMD Ryzen AI XDNA2 NPU executes quantized matrix multiplications from system RAM with zero discrete GPU VRAM.",
            "NVIDIA Nemotron 3.5 Embed supports multilingual text and visual document retrieval across charts and tables.",
            "Bidirectional attention with mean pooling and L2 normalization yields dense semantic embeddings for RAG.",
            "Pixtral vision encoders process variable-resolution document pages with 2D axial rotary embeddings.",
        ]
        report["throughput_benchmarks"] = []
        for n_items in (8, 24):
            batch = [f"[{i}] {base_texts[i % len(base_texts)]}" for i in range(n_items)]
            c0 = proc.cpu_times()
            vecs, st = runner.embed_documents(batch)
            c1 = proc.cpu_times()
            cpu_c = ((c1.user - c0.user) + (c1.system - c0.system)) / max(st.elapsed_s, 1e-6)
            rss_gb = proc.memory_info().rss / (1024**3)
            v_now = process_gpu_vram_mib()
            entry = {
                "num_texts": st.num_inputs,
                "total_tokens": st.total_tokens,
                "packed_chunks": st.packed_chunks,
                "elapsed_s": round(st.elapsed_s, 3),
                "tok_per_sec": round(st.tok_per_sec, 2),
                "texts_per_sec": round(st.items_per_sec, 2),
                "cpu_cores": round(cpu_c, 2),
                "rss_gb": round(rss_gb, 2),
                "npu_dispatches": st.npu_dispatches,
                "process_gpu_vram_mib": v_now,
            }
            report["throughput_benchmarks"].append(entry)
            print(
                f"  N={n_items:2d} ({st.total_tokens:3d} tok, {st.packed_chunks} chunk): "
                f"{st.tok_per_sec:6.1f} tok/s ({st.items_per_sec:5.2f} texts/s) | "
                f"CPU={cpu_c:.2f}c | RSS={rss_gb:.2f} GB | VRAM={v_now} MiB",
                flush=True,
            )

        report["process_gpu_vram_after_mib"] = process_gpu_vram_mib()
        out_path = args.out or (Path(__file__).resolve().parent / "results" / f"{args.model_dir.name}_verification.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved Nemotron 3.5 Embed NPU verification -> {out_path}", flush=True)
    finally:
        runner.close()
        backend.close()


if __name__ == "__main__":
    main()
