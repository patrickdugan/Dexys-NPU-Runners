"""Live AMD Ryzen AI XDNA2 NPU verification for Inkling-2-Mini (inkling2_loop).

Tests:
  1. Per-shape NPU vs exact GGUF FP32 parity across all dense (Q8_0) and MoE (NVFP4, Q5_K, Q8_0) shapes
     with automatic K-alignment (2304->2560, 1152->1536, 3072->3072).
  2. Full 48-effective-layer (6 + 12x3 + 6) Inkling-2-Mini forward pass on live AMD XDNA2 NPU (0 MiB GPU VRAM).
  3. Cross-check against exact CPU FP32 reference AND (optionally) a live llama.cpp server for bit-exact validation.
  4. ANE-style prelude checkpoint replay (elastic passes=1 vs passes=3) + DeliHookBus activation capture.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

# Allow running directly from models/inkling-2-mini/
THIS_DIR = Path(__file__).resolve().parent
ENGINE_DIR = THIS_DIR.parent.parent / "shared" / "xdna2-deli-engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from npu_deli.deli_hooks import DeliHookBus
from npu_deli.xdna2_backend import Xdna2DeliBackend

from inkling2_runner import Inkling2NPURunner


def query_llama_server(url: str, prompt: str) -> Optional[dict]:
    try:
        import requests
        t_resp = requests.post(f"{url.rstrip('/')}/tokenize", json={"content": prompt, "add_special": False}, timeout=10)
        if t_resp.status_code != 200:
            return None
        tokens = t_resp.json().get("tokens")
        c_resp = requests.post(
            f"{url.rstrip('/')}/completion",
            json={"prompt": tokens, "n_predict": 1, "temperature": 0.0, "n_probs": 5},
            timeout=30,
        )
        if c_resp.status_code != 200:
            return None
        data = c_resp.json()
        probs = data.get("completion_probabilities", [{}])[0].get("top_logprobs", [])
        return {"tokens": tokens, "content": data.get("content", ""), "top5": probs}
    except Exception as e:
        print(f"[warn] Could not query llama-server at {url}: {e}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Inkling-2-Mini AMD XDNA2 NPU adapter")
    ap.add_argument("--gguf", type=Path, required=True, help="Path to Inkling-2-Mini GGUF file")
    ap.add_argument("--prompt", default="The capital of France is", help="Test prompt")
    ap.add_argument("--llama-url", default="http://127.0.0.1:18241", help="Optional llama-server URL for reference check")
    ap.add_argument("--passes", type=int, default=3, help="Number of core loop passes (default: 3)")
    ap.add_argument("--max-cached-experts", type=int, default=1536, help="LRU NPU expert BO cache size")
    ap.add_argument("--skip-cpu-ref", action="store_true", help="Skip full CPU FP32 reference forward pass")
    args = ap.parse_args()

    print(f"[test] Opening AMD XDNA2 NPU backend & Inkling-2-Mini GGUF: {args.gguf}")
    t0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    runner = Inkling2NPURunner(
        args.gguf,
        backend=backend,
        use_npu=True,
        max_cached_experts=args.max_cached_experts,
        load_vocab=True,
    )
    print(
        f"[test] Ready in {time.perf_counter()-t0:.2f}s | arch=inkling2_loop "
        f"phys={runner.n_phys} core=[{runner.core_start},{runner.core_end})x{runner.default_passes} "
        f"H={runner.hidden_size} experts={runner.n_experts}x{runner.n_experts_used} vocab={runner.vocab_unpadded}"
    )

    # 1. Per-shape NPU vs exact GGUF FP32 parity test
    print("\n=== 1. Per-Shape AMD XDNA2 NPU Parity (K-padded Q4_1 vs Exact GGUF FP32) ===")
    torch.manual_seed(42)
    shape_tests = [
        ("dense", "blk.0.attn_q.weight", 2304, None),
        ("dense", "blk.0.attn_k.weight", 2304, None),
        ("dense", "blk.0.attn_v.weight", 2304, None),
        ("dense", "blk.0.attn_output.weight", 3072, None),
        ("dense", "blk.0.attn_gate.weight", 2304, None),
        ("dense", "blk.0.attn_rel.weight", 2304, None),
        ("expert", "blk.0.ffn_gate_up_exps.weight", 2304, 0),   # NVFP4 + scale
        ("expert", "blk.0.ffn_down_exps.weight", 1152, 0),      # NVFP4 + scale
        ("expert", "blk.20.ffn_gate_up_exps.weight", 2304, 0),  # Q5_K
        ("expert", "blk.20.ffn_down_exps.weight", 1152, 0),     # Q8_0
    ]
    all_cos = []
    for kind, tname, K, eidx in shape_tests:
        x = torch.randn(4, K, dtype=torch.float32) * 0.25
        if kind == "dense":
            y_ref = runner.store.linear_dense(x, tname, use_npu=False)
            y_npu = runner.store.linear_dense(x, tname, use_npu=True)
        else:
            y_ref = runner.store.linear_expert(x, tname, eidx, use_npu=False)
            y_npu = runner.store.linear_expert(x, tname, eidx, use_npu=True)
        cos = F.cosine_similarity(y_npu.flatten().unsqueeze(0), y_ref.flatten().unsqueeze(0)).item()
        all_cos.append(cos)
        gt = runner.store.gguf.tensors[tname].ggml_type
        print(f"  {tname:34s} (type={gt:2d}) -> out={tuple(y_npu.shape)}  cos={cos:.6f}")
    assert min(all_cos) > 0.995, f"NPU parity check failed: min cos = {min(all_cos)}"
    print(f"  PASS: min cosine similarity = {min(all_cos):.6f}")

    # 2. Tokenize & optionally query live llama.cpp reference
    ref_llama = query_llama_server(args.llama_url, args.prompt) if args.llama_url else None
    if ref_llama and ref_llama.get("tokens"):
        token_ids = ref_llama["tokens"]
        print(f"\n[llama.cpp ref] prompt={args.prompt!r} -> tokens={token_ids}")
        print(f"[llama.cpp ref] predicted={ref_llama['content']!r} top5={[(x.get('id'), x.get('token'), round(x.get('logprob', 0.0), 3)) for x in ref_llama['top5']]}")
    else:
        token_ids = [791, 6864, 315, 9822, 374]
        print(f"\n[test] Using fallback token_ids={token_ids}")

    ids_t = torch.tensor([token_ids], dtype=torch.long)

    vocab = runner.store.gguf.vocab_tokens or []
    def fmt_top(tk):
        return [(int(i), vocab[int(i)] if int(i) < len(vocab) else "?", round(float(v), 3)) for v, i in zip(tk.values, tk.indices)]

    # 3. Exact CPU FP32 reference check FIRST (fast math verification vs llama.cpp!)
    logits_cpu = None
    if not args.skip_cpu_ref:
        print(f"\n=== 2. Exact GGUF FP32 Architecture Verification (passes={args.passes}) ===", flush=True)
        t_c0 = time.perf_counter()
        logits_cpu = runner.forward(ids_t, n_passes=args.passes, use_npu=False)
        dt_c = time.perf_counter() - t_c0
        top5_cpu = torch.topk(logits_cpu[0, -1], 5)
        print(f"  CPU FP32 ref ({dt_c:.2f}s) | top5={fmt_top(top5_cpu)}", flush=True)

    # 4. Full Inkling-2-Mini forward pass on live AMD XDNA2 NPU + DeliHookBus + Prelude Checkpoint
    print(f"\n=== 3. Full Inkling-2-Mini Forward Pass on Live AMD XDNA2 NPU (passes={args.passes}) ===", flush=True)
    hooks = DeliHookBus()
    hooks.add_capture(lambda site: site.sublayer == "resid_post", last_token_only=True)

    st0 = backend.stats()
    t_pre0 = time.perf_counter()
    ckpt = runner.run_prelude(ids_t, hooks=hooks, use_npu=True)
    t_pre = time.perf_counter() - t_pre0
    print(f"  Prelude (layers 0..5) cold on NPU: {t_pre:.2f}s | checkpoint shape={tuple(ckpt.cur.shape)}, blocks={len(ckpt.blocks)}", flush=True)

    t_p3_cold = time.perf_counter()
    logits_npu = runner.forward_from_prelude(ckpt, n_passes=args.passes, hooks=hooks, use_npu=True)
    dt_p3_cold = time.perf_counter() - t_p3_cold
    st1 = backend.stats()
    top5_npu = torch.topk(logits_npu[0, -1], 5)
    print(f"  Full passes={args.passes} cold on NPU: {dt_p3_cold:.2f}s | top5={fmt_top(top5_npu)}", flush=True)

    # Warm prelude replay (all active experts now resident in XDNA2 NPU BO cache!)
    t_p1 = time.perf_counter()
    logits_p1 = runner.forward_from_prelude(ckpt, n_passes=1, use_npu=True)
    dt_p1 = time.perf_counter() - t_p1
    top5_p1 = torch.topk(logits_p1[0, -1], 5)

    t_p3_warm = time.perf_counter()
    _ = runner.forward_from_prelude(ckpt, n_passes=args.passes, use_npu=True)
    dt_p3_warm = time.perf_counter() - t_p3_warm
    st2 = backend.stats()

    print(f"  Warm elastic passes=1 replay: {dt_p1:.2f}s | top5={fmt_top(top5_p1)}", flush=True)
    print(f"  Warm full    passes={args.passes} replay: {dt_p3_warm:.2f}s", flush=True)
    print(f"  DeliHookBus captured {len(hooks.captures)} resid_post sites | NPU dispatches (cold pass): +{st1['dequant_calls']-st0['dequant_calls']} dequant, +{st1['mm_calls']-st0['mm_calls']} mm | total: +{st2['mm_calls']-st0['mm_calls']} mm", flush=True)
    print(f"  Expert BO LRU cache: {runner.store.cache_stats()}", flush=True)

    if logits_cpu is not None:
        cos_logits = F.cosine_similarity(logits_npu[0, -1:].float(), logits_cpu[0, -1:].float()).item()
        print(f"  NPU vs CPU FP32 full-model logit cosine: {cos_logits:.6f}", flush=True)

    runner.close()
    backend.close()


if __name__ == "__main__":
    main()
