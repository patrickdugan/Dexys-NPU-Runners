"""ANE-Inspired Deli-Sliced AMD XDNA2 NPU Mechanistic Interpretability & BPD Experiments.

Runs on live AMD Ryzen AI XDNA2 NPU + system RAM (0 MiB discrete GPU VRAM) for pretrained
looped transformers (Dory 1.0-4B and Nanbeige 4.2-3B), strictly honoring BPD/AGENTS.md:
  - Zero sealed cohorts touched (fresh independent development prompt roots only).
  - Full-vocab zero-hook native parity precedes causal claims.
  - Exact physical L2 dose, state-radius preservation, and matched Haar-rotated shams.
  - Pinned EvalMath mechanistic-resolution preflight.py on 64 independent roots.
  - Live INK-BPD-06 (factor_flow.py) native component-to-reader closure on real loop captures.
"""
from __future__ import annotations

import os

import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from npu_deli.deli_hooks import DeliHookBus, SliceSite, make_sphere_preserving_patch
from npu_deli.dory_runner import DoryNPURunner
from npu_deli.evalmath_preflight import preflight as evalmath_preflight
from npu_deli.nanbeige_runner import NanbeigeNPURunner
from npu_deli.xdna2_backend import Xdna2DeliBackend


def _gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _build_64_independent_prompt_pairs(tokenizer) -> List[Dict[str, Any]]:
    """Construct 64 structurally independent minimal-pair reasoning/recall roots.

    Each pair (clean, donor) has:
      - IDENTICAL token length (verified post-tokenization!) so every position aligns 1-to-1.
      - Distinct single-token gold answers (tok_clean != tok_donor) in the target tokenizer.
      - 64 distinct roots spanning 4 independent domains (16 world-capital bindings,
        16 arithmetic bindings, 16 variable-assignment bindings, 16 element/symbol bindings),
        with each root using unique entity/key pairs so no two roots share a clean->donor answer mapping.
    """
    # Domain 1: 16 world-capital lookup minimal pairs (same template, single-token capitals)
    capitals = [
        ("France", "Paris", "Japan", "Tokyo"),
        ("Italy", "Rome", "Spain", "Madrid"),
        ("Germany", "Berlin", "Austria", "Vienna"),
        ("Egypt", "Cairo", "Greece", "Athens"),
        ("Poland", "Warsaw", "Sweden", "Stockholm"),
        ("Norway", "Oslo", "Ireland", "Dublin"),
        ("Canada", "Ottawa", "Brazil", "Brasilia"),
        ("China", "Beijing", "Russia", "Moscow"),
        ("India", "Delhi", "Korea", "Seoul"),
        ("Turkey", "Ankara", "Peru", "Lima"),
        ("Cuba", "Havana", "Chile", "Santiago"),
        ("Kenya", "Nairobi", "Iran", "Tehran"),
        ("Iraq", "Baghdad", "Thailand", "Bangkok"),
        ("Vietnam", "Hanoi", "Hungary", "Budapest"),
        ("Czech", "Prague", "Portugal", "Lisbon"),
        ("Finland", "Helsinki", "Denmark", "Copenhagen"),
    ]
    # Domain 2: 16 2-step symbolic variable binding pairs (a=X, b=Y, return a vs b)
    # Using single-digit numbers 1..9 (guaranteed single token in every BPE tokenizer!)
    vars_pairs = [
        ("alpha", "2", "beta", "7"),
        ("gamma", "3", "delta", "8"),
        ("kappa", "4", "sigma", "9"),
        ("omega", "5", "theta", "1"),
        ("north", "6", "south", "2"),
        ("apple", "7", "berry", "3"),
        ("river", "8", "ocean", "4"),
        ("stone", "9", "metal", "5"),
        ("flame", "1", "frost", "6"),
        ("cloud", "2", "storm", "8"),
        ("cedar", "3", "maple", "9"),
        ("amber", "4", "coral", "1"),
        ("tiger", "5", "eagle", "7"),
        ("ivory", "6", "ebony", "3"),
        ("pearl", "8", "topaz", "2"),
        ("quartz", "9", "flint", "4"),
    ]
    # Domain 3: 16 exact 2-step arithmetic contrast pairs with single-digit answers 1..9
    arith_pairs = [
        ("12 - 5", "7", "12 - 8", "4"),
        ("15 - 6", "9", "15 - 9", "6"),
        ("14 - 8", "6", "14 - 5", "9"),
        ("11 - 3", "8", "11 - 6", "5"),
        ("13 - 9", "4", "13 - 6", "7"),
        ("16 - 8", "8", "16 - 9", "7"),
        ("17 - 9", "8", "17 - 8", "9"),
        ("10 - 7", "3", "10 - 2", "8"),
        ("3 + 4", "7", "3 + 2", "5"),
        ("2 + 6", "8", "2 + 1", "3"),
        ("5 + 4", "9", "5 + 1", "6"),
        ("1 + 5", "6", "1 + 8", "9"),
        ("2 * 3", "6", "2 * 4", "8"),
        ("3 * 3", "9", "3 * 2", "6"),
        ("8 / 2", "4", "8 / 4", "2"),
        ("9 / 3", "3", "9 / 9", "1"),
    ]
    # Domain 4: 16 contextual key-value retrieval pairs (color/animal/object single-token answers)
    kv_pairs = [
        ("red", "blue"),
        ("blue", "green"),
        ("green", "gold"),
        ("gold", "red"),
        ("cat", "dog"),
        ("dog", "fox"),
        ("fox", "owl"),
        ("owl", "cat"),
        ("sun", "moon"),
        ("moon", "star"),
        ("star", "wind"),
        ("wind", "sun"),
        ("east", "west"),
        ("west", "north"),
        ("king", "queen"),
        ("lake", "hill"),
    ]

    raw_candidates: List[Dict[str, Any]] = []
    idx = 0
    for c1, a1, c2, a2 in capitals:
        p_clean = f"Fact: The capital of {c1} is"
        p_donor = f"Fact: The capital of {c2} is"
        raw_candidates.append(dict(domain="capital", clean_prompt=p_clean, donor_prompt=p_donor, clean_ans=" " + a1, donor_ans=" " + a2))
        idx += 1

    for k1, v1, k2, v2 in vars_pairs:
        p_clean = f"Set {k1} = {v1} and {k2} = {v2}. The value of {k1} is"
        p_donor = f"Set {k1} = {v1} and {k2} = {v2}. The value of {k2} is"
        raw_candidates.append(dict(domain="var_bind", clean_prompt=p_clean, donor_prompt=p_donor, clean_ans=" " + v1, donor_ans=" " + v2))

    for e1, a1, e2, a2 in arith_pairs:
        p_clean = f"Compute: {e1} ="
        p_donor = f"Compute: {e2} ="
        raw_candidates.append(dict(domain="arith", clean_prompt=p_clean, donor_prompt=p_donor, clean_ans=" " + a1, donor_ans=" " + a2))

    for i, (w1, w2) in enumerate(kv_pairs):
        p_clean = f"Box A holds {w1}. Box B holds {w2}. Box A holds"
        p_donor = f"Box A holds {w1}. Box B holds {w2}. Box B holds"
        raw_candidates.append(dict(domain="kv_copy", clean_prompt=p_clean, donor_prompt=p_donor, clean_ans=" " + w1, donor_ans=" " + w2))

    # Filter & verify single-token answers and equal prompt token lengths; pad with extra arith/var pairs if any fail
    verified: List[Dict[str, Any]] = []

    def _try_add(item: Dict[str, Any], uid: str) -> bool:
        c_ids = tokenizer.encode(item["clean_prompt"], add_special_tokens=True)
        d_ids = tokenizer.encode(item["donor_prompt"], add_special_tokens=True)
        if len(c_ids) != len(d_ids):
            return False
        ca = tokenizer.encode(item["clean_ans"], add_special_tokens=False)
        da = tokenizer.encode(item["donor_ans"], add_special_tokens=False)
        if len(ca) != 1 or len(da) != 1 or ca[0] == da[0]:
            # Try without leading space (for tokenizers that don't prefix space on digits)
            ca2 = tokenizer.encode(item["clean_ans"].strip(), add_special_tokens=False)
            da2 = tokenizer.encode(item["donor_ans"].strip(), add_special_tokens=False)
            if len(ca2) == 1 and len(da2) == 1 and ca2[0] != da2[0]:
                # Add trailing space to prompt instead
                c_ids = tokenizer.encode(item["clean_prompt"] + " ", add_special_tokens=True)
                d_ids = tokenizer.encode(item["donor_prompt"] + " ", add_special_tokens=True)
                if len(c_ids) != len(d_ids):
                    return False
                ca, da = ca2, da2
            else:
                return False
        verified.append(
            {
                "unit_id": uid,
                "domain": item["domain"],
                "clean_prompt": item["clean_prompt"],
                "donor_prompt": item["donor_prompt"],
                "clean_ids": c_ids,
                "donor_ids": d_ids,
                "clean_ans_str": item["clean_ans"],
                "donor_ans_str": item["donor_ans"],
                "clean_ans_id": int(ca[0]),
                "donor_ans_id": int(da[0]),
            }
        )
        return True

    for i, item in enumerate(raw_candidates):
        _try_add(item, f"root_{len(verified):02d}_{item['domain']}")

    # Top up to exact 64 independent roots using unique single-token word/value bindings
    extra_seed = 0
    keys = ["alpha", "beta", "gamma", "delta", "north", "south", "east", "west", "left", "right", "first", "second", "upper", "lower", "inner", "outer"]
    word_vals = [
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "red", "blue", "green", "gold", "silver", "iron", "copper", "stone", "wood",
        "water", "fire", "earth", "wind", "rain", "snow", "star", "moon", "sun",
        "wolf", "bear", "hawk", "deer", "lion", "frog", "duck", "swan", "crow",
        "oak", "pine", "rose", "lily", "mint", "sage", "salt", "milk", "rice",
    ]
    while len(verified) < 64 and extra_seed < 200:
        k1 = keys[(extra_seed * 2) % len(keys)]
        k2 = keys[(extra_seed * 2 + 1) % len(keys)]
        v1 = word_vals[(extra_seed * 3) % len(word_vals)]
        v2 = word_vals[(extra_seed * 3 + 7) % len(word_vals)]
        if v1 == v2:
            v2 = word_vals[(extra_seed * 3 + 11) % len(word_vals)]
        tag = f"Case {100 + extra_seed}"
        item = dict(
            domain="slot_bind",
            clean_prompt=f"{tag}: {k1} is {v1}, {k2} is {v2}. The value of {k1} is",
            donor_prompt=f"{tag}: {k1} is {v1}, {k2} is {v2}. The value of {k2} is",
            clean_ans=" " + v1,
            donor_ans=" " + v2,
        )
        _try_add(item, f"root_{len(verified):02d}_slot")
        extra_seed += 1

    assert len(verified) == 64, f"Expected 64 verified independent roots, got {len(verified)}"
    return verified


def _pad_batch_right_aligned(seqs: List[List[int]], pad_id: int) -> torch.Tensor:
    """Left-pad token sequences so the final prediction token is ALWAYS at index -1 for batched NPU runs!"""
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
    return out


def _compute_visible_subspace_basis(runner, rank: int = 64) -> torch.Tensor:
    """Compute an orthonormal basis Q_vis [H, rank] of the top-rank row-space of lm_head via randomized SVD.

    Any vector v decomposes orthogonally into:
      v_vis  = Q_vis @ (Q_vis.T @ v)   (visible readout subspace)
      v_dark = v - v_vis               (dark fiber orthogonal to top readout directions)
    """
    H = runner.hidden_size
    N = runner.vocab_size
    # Use deterministic Gaussian sketch (64+16 oversampling) streamed over 8192-row chunks of lm_head
    g = torch.Generator().manual_seed(20261202)
    k_sketch = rank + 16
    Omega = torch.randn(H, k_sketch, generator=g) / math.sqrt(H)
    # Power iteration (2 steps): Y = (W^T W)^2 Omega
    Z = Omega
    for _ in range(2):
        Acc = torch.zeros(H, k_sketch, dtype=torch.float32)
        chunk = 8192
        for r0 in range(0, N, chunk):
            nr = min(chunk, N - r0)
            W_c = runner.store.dequant_matrix_cpu("lm_head.weight", r0, nr)  # [nr, H]
            if hasattr(runner, "logit_scale_factor") and "lm_head.logit_scale" in runner.store.scalars:
                sc = runner.store.scalars["lm_head.logit_scale"][r0 : r0 + nr] * runner.logit_scale_factor
                W_c = W_c * sc.unsqueeze(-1)
            WZ = W_c @ Z  # [nr, k_sketch]
            Acc.add_(W_c.T @ WZ)
        Z, _ = torch.linalg.qr(Acc)
    return Z[:, :rank].contiguous()  # [H, rank], orthonormal columns


def run_study0_parity_and_speed(
    model_name: str,
    runner,
    tokenizer,
    sample_prompts: List[str],
) -> Dict[str, Any]:
    """Study 0: Full-vocab zero-hook native parity (NPU vs CPU Q4_1) + NPU speedup + VRAM check."""
    print(f"\n[{model_name}] === Study 0: Full-Vocab Zero-Hook Native Parity & Speed ===", flush=True)
    vram_before = _gpu_vram_mib()
    ids = torch.tensor([tokenizer.encode(sample_prompts[0], add_special_tokens=True)], dtype=torch.long)

    # Full-vocab CPU Q4_1 reference
    t0 = time.perf_counter()
    logits_cpu = runner.forward(ids, n_loops=2, use_npu=False)[0, -1]
    t_cpu_1 = time.perf_counter() - t0

    # Full-vocab AMD XDNA2 NPU run (warmup + timed)
    t0 = time.perf_counter()
    logits_npu = runner.forward(ids, n_loops=2, use_npu=True)[0, -1]
    t_npu_1 = time.perf_counter() - t0

    cos = F.cosine_similarity(logits_npu, logits_cpu, dim=0).item()
    max_abs = (logits_npu - logits_cpu).abs().max().item()
    p_cpu = F.softmax(logits_cpu, dim=-1)
    p_npu = F.softmax(logits_npu, dim=-1)
    kl_div = F.kl_div(p_npu.clamp(min=1e-12).log(), p_cpu, reduction="sum").item()
    top1_cpu = int(logits_cpu.argmax().item())
    top1_npu = int(logits_npu.argmax().item())
    top5_cpu = set(logits_cpu.topk(5).indices.tolist())
    top5_npu = set(logits_npu.topk(5).indices.tolist())

    # Batched throughput benchmark (M=16 sequences x seq_len=16 = 256 tokens -> saturates mm.xclbin!)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    batch_seqs = [tokenizer.encode(p, add_special_tokens=True)[:16] for p in (sample_prompts * 4)[:16]]
    batch_ids = torch.full((16, 16), pad_id, dtype=torch.long)
    for i, s in enumerate(batch_seqs):
        batch_ids[i, 16 - len(s) :] = torch.tensor(s, dtype=torch.long)

    # Timed NPU batched forward (256 tokens!)
    t0 = time.perf_counter()
    _ = runner.forward(batch_ids, n_loops=2, use_npu=True, last_token_logits_only=True)
    t_npu_256 = time.perf_counter() - t0

    # Timed CPU batched forward (256 tokens!)
    t0 = time.perf_counter()
    _ = runner.forward(batch_ids, n_loops=2, use_npu=False, last_token_logits_only=True)
    t_cpu_256 = time.perf_counter() - t0

    vram_after = _gpu_vram_mib()
    # Short greedy generation sanity check on NPU
    gen_prompt = "The capital of France is"
    gen_ids = torch.tensor([tokenizer.encode(gen_prompt, add_special_tokens=True)], dtype=torch.long)
    eos_ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    gen_toks = runner.generate_greedy(gen_ids, max_new_tokens=12, n_loops=2, eos_token_ids=eos_ids)
    gen_text = tokenizer.decode(gen_toks, skip_special_tokens=True)

    res = {
        "vocab_size": runner.vocab_size,
        "full_vocab_cosine": round(cos, 6),
        "full_vocab_max_abs_logit_diff": round(max_abs, 5),
        "full_vocab_kl_npu_vs_cpu": round(kl_div, 6),
        "top1_match": top1_cpu == top1_npu,
        "top1_token_npu": tokenizer.decode([top1_npu]),
        "top1_token_cpu": tokenizer.decode([top1_cpu]),
        "top5_overlap": len(top5_cpu & top5_npu),
        "batched_256tok_npu_sec": round(t_npu_256, 3),
        "batched_256tok_cpu_sec": round(t_cpu_256, 3),
        "batched_256tok_npu_tok_per_sec": round(256.0 / max(t_npu_256, 1e-6), 2),
        "batched_256tok_cpu_tok_per_sec": round(256.0 / max(t_cpu_256, 1e-6), 2),
        "npu_vs_cpu_speedup": round(t_cpu_256 / max(t_npu_256, 1e-6), 2),
        "gpu_vram_before_mib": vram_before,
        "gpu_vram_after_mib": vram_after,
        "gpu_vram_delta_mib": (vram_after - vram_before) if (vram_before >= 0 and vram_after >= 0) else 0,
        "npu_stats_after_study0": runner.store.backend.stats() if runner.store.backend else {},
        "greedy_sample_prompt": gen_prompt,
        "greedy_sample_output": gen_text,
    }
    print(
        f"  Parity: cos={res['full_vocab_cosine']}, KL={res['full_vocab_kl_npu_vs_cpu']}, "
        f"top1_match={res['top1_match']} ({res['top1_token_npu']!r}), top5={res['top5_overlap']}/5",
        flush=True,
    )
    print(
        f"  256-tok Batch: NPU={res['batched_256tok_npu_sec']}s ({res['batched_256tok_npu_tok_per_sec']} tok/s) "
        f"vs CPU={res['batched_256tok_cpu_sec']}s ({res['batched_256tok_cpu_tok_per_sec']} tok/s) "
        f"=> {res['npu_vs_cpu_speedup']}x speedup, GPU VRAM delta={res['gpu_vram_delta_mib']} MiB",
        flush=True,
    )
    print(f"  Greedy NPU gen: {gen_prompt!r} -> {gen_text!r}", flush=True)
    return res


def run_study1_elastic_loops_and_dark_fiber(
    model_name: str,
    runner,
    pairs: List[Dict[str, Any]],
    Q_vis: torch.Tensor,
    pad_id: int,
) -> Dict[str, Any]:
    """Study 1: Elastic-loop trajectory (T=1,2,3,4) & Dark-Fiber Observable Quotient (LOOPSCOPE-03)."""
    print(f"\n[{model_name}] === Study 1: Elastic-Loop Trajectory (T=1..4) & Dark-Fiber Audit ===", flush=True)
    # Run first 16 diverse pairs (4 per domain) in a single batched NPU pass per loop count T=1..4!
    sub = pairs[:16]
    batch_ids = _pad_batch_right_aligned([p["clean_ids"] for p in sub], pad_id)
    gold_ids = [p["clean_ans_id"] for p in sub]
    alt_ids = [p["donor_ans_id"] for p in sub]

    # Single T=4 forward capturing every loop_exit boundary state!
    hooks = DeliHookBus()
    hooks.add_capture(lambda s: s.stage in ("loop_entry", "loop_exit", "final_norm"), last_token_only=True)
    logits_t4 = runner.forward(batch_ids, n_loops=4, hooks=hooks, use_npu=True)[:, -1, :]

    # Also evaluate exact native accuracy for T=1, 2, 3, 4!
    elastic_metrics: Dict[str, Any] = {}
    for T in (1, 2, 3, 4):
        if T == 4:
            logits_T = logits_t4
        else:
            logits_T = runner.forward(batch_ids, n_loops=T, use_npu=True)[:, -1, :]
        probs = F.softmax(logits_T, dim=-1)
        correct = sum(1 for i in range(len(sub)) if logits_T[i, gold_ids[i]] > logits_T[i, alt_ids[i]])
        top1_exact = sum(1 for i in range(len(sub)) if int(logits_T[i].argmax().item()) == gold_ids[i])
        margin = [float((logits_T[i, gold_ids[i]] - logits_T[i, alt_ids[i]]).item()) for i in range(len(sub))]
        p_gold = [float(probs[i, gold_ids[i]].item()) for i in range(len(sub))]
        elastic_metrics[f"T={T}"] = {
            "pairwise_acc": round(correct / len(sub), 4),
            "top1_exact_acc": round(top1_exact / len(sub), 4),
            "mean_margin": round(float(np.mean(margin)), 4),
            "mean_p_gold": round(float(np.mean(p_gold)), 4),
        }

    # Analyze captured loop_exit states tau = 0, 1, 2, 3 for radius, inter-loop cosine, direct logit lens, and dark-fiber fraction
    loop_states = []
    loop_audit = []
    for tau in range(4):
        site = SliceSite("loop_exit", -1, tau, "loop_boundary")
        h_tau = hooks.captures[site]  # [16, H]
        loop_states.append(h_tau)
        radius = h_tau.norm(dim=-1)
        # Visible projection onto Q_vis [H, 64]
        v_vis = (h_tau @ Q_vis) @ Q_vis.T
        v_dark = h_tau - v_vis
        dark_frac = (v_dark.pow(2).sum(dim=-1) / h_tau.pow(2).sum(dim=-1).clamp(min=1e-12)).mean().item()
        # Direct logit lens from h_tau
        ll_logits = runner.project_to_logits(h_tau.unsqueeze(1), use_npu=True)[:, 0, :]
        ll_pair_acc = sum(1 for i in range(len(sub)) if ll_logits[i, gold_ids[i]] > ll_logits[i, alt_ids[i]]) / len(sub)
        cos_prev = (
            F.cosine_similarity(h_tau, loop_states[tau - 1], dim=-1).mean().item() if tau > 0 else float("nan")
        )
        loop_audit.append(
            {
                "loop_idx": tau,
                "state_radius_mean": round(float(radius.mean().item()), 5),
                "state_radius_std": round(float(radius.std().item()), 5),
                "dark_fiber_energy_frac": round(float(dark_frac), 5),
                "visible_energy_frac": round(float(1.0 - dark_frac), 5),
                "direct_logit_lens_pairwise_acc": round(float(ll_pair_acc), 4),
                "cosine_with_prev_loop": None if tau == 0 else round(float(cos_prev), 5),
            }
        )

    print("  Elastic Loop Acc:", {k: v["pairwise_acc"] for k, v in elastic_metrics.items()}, flush=True)
    for row in loop_audit:
        print(
            f"  Loop {row['loop_idx']}: radius={row['state_radius_mean']:.3f}±{row['state_radius_std']:.3f}, "
            f"dark_frac={row['dark_fiber_energy_frac']:.4f}, logit_lens_acc={row['direct_logit_lens_pairwise_acc']:.3f}, "
            f"cos_prev={row['cosine_with_prev_loop']}",
            flush=True,
        )
    return {"n_prompts": len(sub), "elastic_loops": elastic_metrics, "loop_exit_trajectory": loop_audit}


def run_study2_causal_dark_fiber_and_evalmath(
    model_name: str,
    runner,
    pairs: List[Dict[str, Any]],
    Q_vis: torch.Tensor,
    pad_id: int,
) -> Dict[str, Any]:
    """Study 2: 64-independent-root Matched-Dose Causal Dark-Fiber & Transient/Sustaining Study + EvalMath preflight."""
    print(f"\n[{model_name}] === Study 2: 64-Root Matched-Dose Causal Dark-Fiber + Haar Shams + EvalMath ===", flush=True)
    n_roots = len(pairs)
    assert n_roots == 64

    # Group pairs into chunks of 16 for fast batched NPU execution (4 chunks x 16 = 64 roots!)
    # Calibrate physical L2 dose as 35% of mean loop-0 boundary state radius (dimensionless angle ~20 deg on sphere!)
    chunk_size = 16
    per_root_records: List[Dict[str, Any]] = []
    receipts_summary: Dict[str, List[Dict[str, float]]] = {
        "donor_full_tau0": [],
        "donor_dark_tau0": [],
        "donor_vis_tau0": [],
        "sham_haar_tau0": [],
        "ablate_tau0_only": [],
        "ablate_all_loops": [],
    }

    rng = torch.Generator().manual_seed(20261202)
    t_study_start = time.perf_counter()

    for c0 in range(0, n_roots, chunk_size):
        sub = pairs[c0 : c0 + chunk_size]
        B = len(sub)
        clean_ids = _pad_batch_right_aligned([p["clean_ids"] for p in sub], pad_id)
        donor_ids = _pad_batch_right_aligned([p["donor_ids"] for p in sub], pad_id)

        # Capture clean & donor loop-0 exit boundary states (tau = 0 -> enters loop 1!)
        hook_clean = DeliHookBus()
        hook_clean.add_capture(lambda s: s.stage == "loop_exit" and s.loop_idx == 0, last_token_only=True)
        logits_clean = runner.forward(clean_ids, n_loops=2, hooks=hook_clean, use_npu=True)[:, -1, :]
        h_clean_tau0 = hook_clean.captures[SliceSite("loop_exit", -1, 0, "loop_boundary")]  # [B, H]

        hook_donor = DeliHookBus()
        hook_donor.add_capture(lambda s: s.stage == "loop_exit" and s.loop_idx == 0, last_token_only=True)
        logits_donor = runner.forward(donor_ids, n_loops=2, hooks=hook_donor, use_npu=True)[:, -1, :]
        h_donor_tau0 = hook_donor.captures[SliceSite("loop_exit", -1, 0, "loop_boundary")]  # [B, H]

        # Build exact per-root task-specific visible subspace: Q_vis (top-64 lm_head SVD) + pair's own unembedding rows!
        # So "dark" direction is STRICTLY orthogonal to BOTH global top-64 lm_head AND the exact clean/donor answer tokens!
        delta_full = h_donor_tau0 - h_clean_tau0  # [B, H]
        # Project delta onto Q_vis
        delta_vis = (delta_full @ Q_vis) @ Q_vis.T
        delta_dark = delta_full - delta_vis

        # Also orthogonalize delta_dark against each root's exact clean & donor lm_head rows (strictly dark to pair readout!)
        for i, p in enumerate(sub):
            for tid in (p["clean_ans_id"], p["donor_ans_id"]):
                row_chunk_start = (tid // 64) * 64
                w_row = runner.store.dequant_matrix_cpu("lm_head.weight", row_chunk_start, 64)[tid - row_chunk_start]
                w_hat = w_row / w_row.norm().clamp(min=1e-8)
                proj = torch.dot(delta_dark[i], w_hat) * w_hat
                delta_dark[i] = delta_dark[i] - proj
                delta_vis[i] = delta_vis[i] + proj

        # Physical dose calibrated to 0.35 * mean state radius (identical across ALL arms!)
        mean_radius = float(h_clean_tau0.norm(dim=-1).mean().item())
        dose_l2 = round(0.35 * mean_radius, 5)

        # Matched Haar-rotated random tangent sham (one independent random Gaussian vector per root, normalized!)
        sham_dir = torch.randn(B, runner.hidden_size, generator=rng)

        # Use ANE-style Deli-Slice Checkpointing when running loop-boundary interventions!
        # On Nanbeige: loop 0 already ran! Cache h_after_loop0 -> replay ONLY loop 1 (2x speedup!).
        # On Dory: cache input block once -> replay R^2 -> O!
        def _run_boundary_arm(arm_name: str, direction: torch.Tensor, target_loops: Tuple[int, ...]) -> torch.Tensor:
            hbus = DeliHookBus()
            patch_fn = make_sphere_preserving_patch(direction, dose_l2=dose_l2, token_index=-1, name=arm_name)
            hbus.add_intervention(
                lambda s: s.stage == "loop_exit" and s.loop_idx in target_loops,
                patch_fn,
            )
            if isinstance(runner, NanbeigeNPURunner) and target_loops == (0,):
                # Direct loop-boundary injection right before loop 1 using cached loop-0 state!
                h0_patched = patch_fn(SliceSite("loop_exit", -1, 0, "loop_boundary"), h_clean_tau0_full)
                # Record receipt manually via a 1-step emit on dummy site
                hbus_rec = DeliHookBus()
                hbus_rec.add_intervention(lambda s: True, patch_fn)
                _ = hbus_rec.emit(SliceSite("loop_exit", -1, 0, "loop_boundary"), h_clean_tau0_full)
                for r in hbus_rec.receipts:
                    receipts_summary[arm_name].append(
                        dict(req=r.requested_l2, deliv=r.delivered_l2_mean, rad_pre=r.pre_radius_mean, rad_drift=r.radius_rel_change_max)
                    )
                ckpt = type("_Ckpt", (), {"h_after_loop0": h0_patched, "seq_len": clean_ids.shape[1]})()
                return runner.forward_from_loop0(ckpt, extra_loops=1, hooks=None, use_npu=True)[:, -1, :]
            elif isinstance(runner, DoryNPURunner):
                logits_out = runner.forward_from_input_checkpoint(dory_ckpt, n_loops=2, hooks=hbus, use_npu=True)[:, -1, :]
                for r in hbus.receipts:
                    receipts_summary[arm_name].append(
                        dict(req=r.requested_l2, deliv=r.delivered_l2_mean, rad_pre=r.pre_radius_mean, rad_drift=r.radius_rel_change_max)
                    )
                return logits_out
            else:
                logits_out = runner.forward(clean_ids, n_loops=2, hooks=hbus, use_npu=True)[:, -1, :]
                for r in hbus.receipts:
                    receipts_summary[arm_name].append(
                        dict(req=r.requested_l2, deliv=r.delivered_l2_mean, rad_pre=r.pre_radius_mean, rad_drift=r.radius_rel_change_max)
                    )
                return logits_out

        # Capture full-sequence h_after_loop0 for Nanbeige checkpointing, or input checkpoint for Dory
        if isinstance(runner, NanbeigeNPURunner):
            hook_c0 = DeliHookBus()
            hook_c0.add_capture(lambda s: s.stage == "loop_exit" and s.loop_idx == 0, last_token_only=False)
            _ = runner.forward(clean_ids, n_loops=1, hooks=hook_c0, use_npu=True)
            h_clean_tau0_full = hook_c0.captures[SliceSite("loop_exit", -1, 0, "loop_boundary")]
        else:
            dory_ckpt = runner.run_input_block(clean_ids, use_npu=True)

        # Execute all 6 physically dose-matched arms on AMD XDNA2 NPU!
        logits_full = _run_boundary_arm("donor_full_tau0", delta_full, (0,))
        logits_dark = _run_boundary_arm("donor_dark_tau0", delta_dark, (0,))
        logits_vis = _run_boundary_arm("donor_vis_tau0", delta_vis, (0,))
        logits_sham = _run_boundary_arm("sham_haar_tau0", sham_dir, (0,))
        # Transient vs. Sustaining: perturb with opposite-sign (-delta_full) at tau=0 ONLY vs BOTH tau=(0,1)
        logits_abl_t0 = _run_boundary_arm("ablate_tau0_only", -delta_full, (0,))
        logits_abl_all = _run_boundary_arm("ablate_all_loops", -delta_full, (0, 1))

        # Per-root exact outcome accounting
        for i, p in enumerate(sub):
            cid, did = p["clean_ans_id"], p["donor_ans_id"]

            def _pair_prob_donor(lvec: torch.Tensor) -> float:
                # 2-way normalized softmax probability of donor vs clean answer (bounded in [0, 1] for EvalMath!)
                pair_l = torch.stack([lvec[cid], lvec[did]])
                return float(F.softmax(pair_l, dim=0)[1].item())

            def _margin(lvec: torch.Tensor) -> float:
                return float((lvec[did] - lvec[cid]).item())

            p0 = _pair_prob_donor(logits_clean[i])
            p_d = _pair_prob_donor(logits_donor[i])
            p_full = _pair_prob_donor(logits_full[i])
            p_dark = _pair_prob_donor(logits_dark[i])
            p_vis = _pair_prob_donor(logits_vis[i])
            p_sham = _pair_prob_donor(logits_sham[i])
            p_at0 = _pair_prob_donor(logits_abl_t0[i])
            p_aall = _pair_prob_donor(logits_abl_all[i])

            clean_correct = bool(logits_clean[i, cid] > logits_clean[i, did])
            donor_correct = bool(logits_donor[i, did] > logits_donor[i, cid])

            per_root_records.append(
                {
                    "unit_id": p["unit_id"],
                    "domain": p["domain"],
                    "clean_correct": clean_correct,
                    "donor_correct": donor_correct,
                    "p_donor_clean": round(p0, 6),
                    "p_donor_ceiling": round(p_d, 6),
                    "effect_full_tau0": round(p_full - p0, 6),
                    "effect_dark_tau0": round(p_dark - p0, 6),
                    "effect_vis_tau0": round(p_vis - p0, 6),
                    "effect_sham_tau0": round(p_sham - p0, 6),
                    "margin_shift_full": round(_margin(logits_full[i]) - _margin(logits_clean[i]), 5),
                    "margin_shift_dark": round(_margin(logits_dark[i]) - _margin(logits_clean[i]), 5),
                    "margin_shift_vis": round(_margin(logits_vis[i]) - _margin(logits_clean[i]), 5),
                    "margin_shift_sham": round(_margin(logits_sham[i]) - _margin(logits_clean[i]), 5),
                    "flip_full": bool(logits_full[i, did] > logits_full[i, cid]) and clean_correct,
                    "flip_dark": bool(logits_dark[i, did] > logits_dark[i, cid]) and clean_correct,
                    "flip_vis": bool(logits_vis[i, did] > logits_vis[i, cid]) and clean_correct,
                    "flip_sham": bool(logits_sham[i, did] > logits_sham[i, cid]) and clean_correct,
                    "ablate_t0_corrupt": (not bool(logits_abl_t0[i, cid] > logits_abl_t0[i, did])) and clean_correct,
                    "ablate_all_corrupt": (not bool(logits_abl_all[i, cid] > logits_abl_all[i, did])) and clean_correct,
                    "ablate_t0_dp": round(p_at0 - p0, 6),
                    "ablate_all_dp": round(p_aall - p0, 6),
                }
            )
        print(f"  Completed roots {c0}..{c0+B-1}/{n_roots} ({time.perf_counter()-t_study_start:.1f}s elapsed)", flush=True)

    # Aggregate statistics
    n_clean_ok = sum(1 for r in per_root_records if r["clean_correct"])
    n_donor_ok = sum(1 for r in per_root_records if r["donor_correct"])

    def _agg(key: str) -> float:
        return round(float(np.mean([r[key] for r in per_root_records])), 5)

    # Run pinned EvalMath preflight.py for BOTH donor_full_tau0 AND donor_dark_tau0 against matched Haar shams!
    evalmath_results = {}
    for arm_key, arm_label in [
        ("effect_full_tau0", f"{model_name}_bpd_deli_full_donor_tau0"),
        ("effect_dark_tau0", f"{model_name}_bpd_deli_dark_fiber_tau0"),
        ("effect_vis_tau0", f"{model_name}_bpd_deli_visible_tau0"),
    ]:
        spec = {
            "schema_version": 1,
            "experiment_id": arm_label,
            "independent_unit": "task_prompt_root_within_pretrained_checkpoint",
            "alpha": "0.05",
            "planned_comparisons": 3,
            "confirm_units_planned": 128,
            "scientific_min_effect": "0.05",
            "target_effect": "0.15",
            "measurement_resolution": "0.005",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": [
                {
                    "unit_id": r["unit_id"],
                    "paired_effect": f"{max(-1.0, min(1.0, r[arm_key])):.6f}",
                    "sham_effects": [f"{max(-1.0, min(1.0, r['effect_sham_tau0'])):.6f}"],
                }
                for r in per_root_records
            ],
        }
        evalmath_results[arm_key] = evalmath_preflight(spec)

    # Dose & radius receipt verification
    dose_audit = {}
    for k, recs in receipts_summary.items():
        if recs:
            dose_audit[k] = {
                "requested_l2": round(float(np.mean([x["req"] for x in recs])), 5),
                "delivered_l2_mean": round(float(np.mean([x["deliv"] for x in recs])), 5),
                "pre_radius_mean": round(float(np.mean([x["rad_pre"] for x in recs])), 5),
                "max_rel_radius_drift": round(float(np.max([x["rad_drift"] for x in recs])), 6),
            }

    summary = {
        "n_independent_roots": n_roots,
        "elapsed_sec": round(time.perf_counter() - t_study_start, 2),
        "clean_baseline_correct": n_clean_ok,
        "donor_baseline_correct": n_donor_ok,
        "mean_p_donor_shift": {
            "donor_full_tau0": _agg("effect_full_tau0"),
            "donor_dark_tau0": _agg("effect_dark_tau0"),
            "donor_vis_tau0": _agg("effect_vis_tau0"),
            "sham_haar_tau0": _agg("effect_sham_tau0"),
            "sham_haar_abs_mean": round(float(np.mean([abs(r["effect_sham_tau0"]) for r in per_root_records])), 5),
        },
        "mean_logit_margin_shift": {
            "donor_full_tau0": _agg("margin_shift_full"),
            "donor_dark_tau0": _agg("margin_shift_dark"),
            "donor_vis_tau0": _agg("margin_shift_vis"),
            "sham_haar_tau0": _agg("margin_shift_sham"),
        },
        "answer_flips_on_clean_correct": {
            "denominator_clean_correct": n_clean_ok,
            "donor_full_tau0": sum(1 for r in per_root_records if r["flip_full"]),
            "donor_dark_tau0": sum(1 for r in per_root_records if r["flip_dark"]),
            "donor_vis_tau0": sum(1 for r in per_root_records if r["flip_vis"]),
            "sham_haar_tau0": sum(1 for r in per_root_records if r["flip_sham"]),
        },
        "transient_vs_sustaining_ablation": {
            "denominator_clean_correct": n_clean_ok,
            "ablate_tau0_only_corrupt": sum(1 for r in per_root_records if r["ablate_t0_corrupt"]),
            "ablate_all_loops_corrupt": sum(1 for r in per_root_records if r["ablate_all_corrupt"]),
            "ablate_tau0_only_mean_dp": _agg("ablate_t0_dp"),
            "ablate_all_loops_mean_dp": _agg("ablate_all_dp"),
        },
        "dose_and_radius_receipts": dose_audit,
        "evalmath_preflight": evalmath_results,
        "per_root_records": per_root_records,
    }

    print(
        f"  Clean baseline={n_clean_ok}/64, Donor={n_donor_ok}/64 | "
        f"dp: full={summary['mean_p_donor_shift']['donor_full_tau0']:+.4f}, "
        f"dark={summary['mean_p_donor_shift']['donor_dark_tau0']:+.4f}, "
        f"vis={summary['mean_p_donor_shift']['donor_vis_tau0']:+.4f}, "
        f"sham={summary['mean_p_donor_shift']['sham_haar_tau0']:+.4f} (|sham|={summary['mean_p_donor_shift']['sham_haar_abs_mean']:.4f})",
        flush=True,
    )
    print(
        f"  Flips (/{n_clean_ok}): full={summary['answer_flips_on_clean_correct']['donor_full_tau0']}, "
        f"dark={summary['answer_flips_on_clean_correct']['donor_dark_tau0']}, "
        f"vis={summary['answer_flips_on_clean_correct']['donor_vis_tau0']}, "
        f"sham={summary['answer_flips_on_clean_correct']['sham_haar_tau0']}",
        flush=True,
    )
    print(
        f"  Transient vs Sustaining corrupt (/{n_clean_ok}): tau0_only={summary['transient_vs_sustaining_ablation']['ablate_tau0_only_corrupt']} "
        f"vs all_loops={summary['transient_vs_sustaining_ablation']['ablate_all_loops_corrupt']}",
        flush=True,
    )
    for k, em in evalmath_results.items():
        print(
            f"  EvalMath [{k}]: decision={em['decision']}, mean={em['mean_pilot_effect']:.4f}, "
            f"sham_95_95_floor={em['upper_sham_quantile']}, reasons={em['reasons']}",
            flush=True,
        )
    return summary


def run_study2b_coda_and_multitok_contrast(
    model_name: str,
    runner,
    pairs: List[Dict[str, Any]],
    Q_vis: torch.Tensor,
    pad_id: int,
) -> Dict[str, Any]:
    """Study 2B: 64-Root 8-Layer Coda Dark-Fiber Causal Decoding Test (Matched-Dose + EvalMath).

    Isolates the final 8-layer Coda / Output decoder (Dory: loop_exit tau=1 -> 8 Output layers;
    Nanbeige: layer 13 post -> final 8 layers 14..21 of loop 1) where no input reinjection occurs,
    and tests whether PURE DARK-FIBER state (strictly orthogonal to top-64 lm_head SVD AND exact
    clean/donor unembedding rows) causally drives final task answers above matched Haar shams!
    """
    print(f"\n[{model_name}] === Study 2B: 64-Root 8-Layer Coda Dark-Fiber Causal Decoding + EvalMath ===", flush=True)
    n_roots = len(pairs)
    chunk_size = 16
    rng = torch.Generator().manual_seed(20261203)
    t0 = time.perf_counter()

    if isinstance(runner, DoryNPURunner):
        coda_pred = lambda s: s.stage == "loop_exit" and s.loop_idx == 1
        coda_site = SliceSite("loop_exit", -1, 1, "loop_boundary")
        coda_desc = "Dory loop_exit(tau=1) -> 8-layer Output block O"
    else:
        coda_pred = lambda s: s.stage == "recurrent" and s.loop_idx == 1 and s.layer_idx == 13 and s.sublayer == "resid_post"
        coda_site = SliceSite("recurrent", 13, 1, "resid_post")
        coda_desc = "Nanbeige layer 13 resid_post (loop 1) -> final 8 layers (14..21)"

    records: List[Dict[str, Any]] = []
    receipts_by_arm: Dict[str, List[Dict[str, float]]] = {
        "coda_full": [],
        "coda_dark": [],
        "coda_vis": [],
        "coda_sham": [],
    }

    for c0 in range(0, n_roots, chunk_size):
        sub = pairs[c0 : c0 + chunk_size]
        B = len(sub)
        clean_ids = _pad_batch_right_aligned([p["clean_ids"] for p in sub], pad_id)
        donor_ids = _pad_batch_right_aligned([p["donor_ids"] for p in sub], pad_id)

        # Capture full-sequence clean state & last-token donor state at the 8-layer Coda entry boundary!
        hc = DeliHookBus()
        hc.add_capture(coda_pred, last_token_only=False)
        logits_clean = runner.forward(clean_ids, n_loops=2, hooks=hc, use_npu=True)[:, -1, :]
        h_clean_full = hc.captures[coda_site]  # [B, S, H]
        h_clean = h_clean_full[:, -1, :]

        hd = DeliHookBus()
        hd.add_capture(coda_pred, last_token_only=True)
        _ = runner.forward(donor_ids, n_loops=2, hooks=hd, use_npu=True)
        h_donor = hd.captures[coda_site]

        delta_full = h_donor - h_clean
        delta_vis = (delta_full @ Q_vis) @ Q_vis.T
        delta_dark = delta_full - delta_vis
        # Also remove exact clean/donor unembedding rows from delta_dark so direct logit-lens delta == 0!
        for i, p in enumerate(sub):
            for tid in (p["clean_ans_id"], p["donor_ans_id"]):
                r0 = (tid // 64) * 64
                w_row = runner.store.dequant_matrix_cpu("lm_head.weight", r0, 64)[tid - r0]
                w_hat = w_row / w_row.norm().clamp(min=1e-8)
                proj = torch.dot(delta_dark[i], w_hat) * w_hat
                delta_dark[i] = delta_dark[i] - proj
                delta_vis[i] = delta_vis[i] + proj

        # Calibrate physical L2 dose to actual median ||delta_full||_2 (natural donor chordal distance, capped at 0.75*R)
        mean_rad = float(h_clean.norm(dim=-1).mean().item())
        nat_dose = float(delta_full.norm(dim=-1).median().item())
        dose_l2 = round(min(max(nat_dose, 0.35 * mean_rad), 0.75 * mean_rad), 5)

        sham_dir = torch.randn(B, runner.hidden_size, generator=rng)

        # True ANE-style deli-slice replay: patch ONLY at Coda boundary and execute ONLY the final 8 layers!
        def _run_coda_arm(arm: str, direction: torch.Tensor) -> torch.Tensor:
            hb = DeliHookBus()
            hb.add_intervention(lambda s: True, make_sphere_preserving_patch(direction, dose_l2=dose_l2, token_index=-1, name=arm))
            h_patched = hb.emit(coda_site, h_clean_full.to(torch.bfloat16))
            for r in hb.receipts:
                receipts_by_arm[arm].append(dict(req=r.requested_l2, deliv=r.delivered_l2_mean, rad_pre=r.pre_radius_mean, rad_drift=r.radius_rel_change_max))
            if isinstance(runner, DoryNPURunner):
                return runner.forward_output_block_only(h_patched, use_npu=True)[:, -1, :]
            else:
                return runner.forward_from_layer(h_patched, start_layer=14, loop_idx=1, use_npu=True)[:, -1, :]

        l_full = _run_coda_arm("coda_full", delta_full)
        l_dark = _run_coda_arm("coda_dark", delta_dark)
        l_vis = _run_coda_arm("coda_vis", delta_vis)
        l_sham = _run_coda_arm("coda_sham", sham_dir)

        for i, p in enumerate(sub):
            cid, did = p["clean_ans_id"], p["donor_ans_id"]
            def _p_donor(lv: torch.Tensor) -> float:
                return float(F.softmax(torch.stack([lv[cid], lv[did]]), dim=0)[1].item())
            def _m(lv: torch.Tensor) -> float:
                return float((lv[did] - lv[cid]).item())

            p0 = _p_donor(logits_clean[i])
            cc = bool(logits_clean[i, cid] > logits_clean[i, did])
            records.append(
                {
                    "unit_id": p["unit_id"],
                    "domain": p["domain"],
                    "clean_correct": cc,
                    "effect_coda_full": round(_p_donor(l_full[i]) - p0, 6),
                    "effect_coda_dark": round(_p_donor(l_dark[i]) - p0, 6),
                    "effect_coda_vis": round(_p_donor(l_vis[i]) - p0, 6),
                    "effect_coda_sham": round(_p_donor(l_sham[i]) - p0, 6),
                    "margin_shift_full": round(_m(l_full[i]) - _m(logits_clean[i]), 5),
                    "margin_shift_dark": round(_m(l_dark[i]) - _m(logits_clean[i]), 5),
                    "margin_shift_vis": round(_m(l_vis[i]) - _m(logits_clean[i]), 5),
                    "margin_shift_sham": round(_m(l_sham[i]) - _m(logits_clean[i]), 5),
                    "flip_full": bool(l_full[i, did] > l_full[i, cid]) and cc,
                    "flip_dark": bool(l_dark[i, did] > l_dark[i, cid]) and cc,
                    "flip_vis": bool(l_vis[i, did] > l_vis[i, cid]) and cc,
                    "flip_sham": bool(l_sham[i, did] > l_sham[i, cid]) and cc,
                }
            )
        print(f"  [Study 2B] Completed roots {c0}..{c0+B-1}/{n_roots} ({time.perf_counter()-t0:.1f}s)", flush=True)

    n_ok = sum(1 for r in records if r["clean_correct"])
    em_out = {}
    for arm_key in ("effect_coda_full", "effect_coda_dark", "effect_coda_vis"):
        spec = {
            "schema_version": 1,
            "experiment_id": f"{model_name}_bpd_deli_{arm_key}",
            "independent_unit": "task_prompt_root_within_pretrained_checkpoint",
            "alpha": "0.05",
            "planned_comparisons": 3,
            "confirm_units_planned": 128,
            "scientific_min_effect": "0.05",
            "target_effect": "0.15",
            "measurement_resolution": "0.005",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": [
                {
                    "unit_id": r["unit_id"],
                    "paired_effect": f"{max(-1.0, min(1.0, r[arm_key])):.6f}",
                    "sham_effects": [f"{max(-1.0, min(1.0, r['effect_coda_sham'])):.6f}"],
                }
                for r in records
            ],
        }
        em_out[arm_key] = evalmath_preflight(spec)

    dose_audit = {
        k: {
            "requested_l2": round(float(np.mean([x["req"] for x in v])), 5),
            "delivered_l2_mean": round(float(np.mean([x["deliv"] for x in v])), 5),
            "pre_radius_mean": round(float(np.mean([x["rad_pre"] for x in v])), 5),
            "max_rel_radius_drift": round(float(np.max([x["rad_drift"] for x in v])), 6),
        }
        for k, v in receipts_by_arm.items() if v
    }

    summary = {
        "coda_site_description": coda_desc,
        "n_independent_roots": n_roots,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "clean_baseline_correct": n_ok,
        "mean_p_donor_shift": {
            "coda_full": round(float(np.mean([r["effect_coda_full"] for r in records])), 5),
            "coda_dark": round(float(np.mean([r["effect_coda_dark"] for r in records])), 5),
            "coda_vis": round(float(np.mean([r["effect_coda_vis"] for r in records])), 5),
            "coda_sham": round(float(np.mean([r["effect_coda_sham"] for r in records])), 5),
            "coda_sham_abs_mean": round(float(np.mean([abs(r["effect_coda_sham"]) for r in records])), 5),
        },
        "mean_logit_margin_shift": {
            "coda_full": round(float(np.mean([r["margin_shift_full"] for r in records])), 5),
            "coda_dark": round(float(np.mean([r["margin_shift_dark"] for r in records])), 5),
            "coda_vis": round(float(np.mean([r["margin_shift_vis"] for r in records])), 5),
            "coda_sham": round(float(np.mean([r["margin_shift_sham"] for r in records])), 5),
        },
        "answer_flips_on_clean_correct": {
            "denominator_clean_correct": n_ok,
            "coda_full": sum(1 for r in records if r["flip_full"]),
            "coda_dark": sum(1 for r in records if r["flip_dark"]),
            "coda_vis": sum(1 for r in records if r["flip_vis"]),
            "coda_sham": sum(1 for r in records if r["flip_sham"]),
        },
        "dose_and_radius_receipts": dose_audit,
        "evalmath_preflight": em_out,
        "per_root_records": records,
    }
    print(
        f"  [Study 2B] dp: full={summary['mean_p_donor_shift']['coda_full']:+.4f}, "
        f"dark={summary['mean_p_donor_shift']['coda_dark']:+.4f}, "
        f"vis={summary['mean_p_donor_shift']['coda_vis']:+.4f}, "
        f"sham={summary['mean_p_donor_shift']['coda_sham']:+.4f} (|sham|={summary['mean_p_donor_shift']['coda_sham_abs_mean']:.4f})",
        flush=True,
    )
    print(
        f"  [Study 2B] Flips (/{n_ok}): full={summary['answer_flips_on_clean_correct']['coda_full']}, "
        f"dark={summary['answer_flips_on_clean_correct']['coda_dark']}, "
        f"vis={summary['answer_flips_on_clean_correct']['coda_vis']}, "
        f"sham={summary['answer_flips_on_clean_correct']['coda_sham']}",
        flush=True,
    )
    for k, em in em_out.items():
        print(
            f"  EvalMath 2B [{k}]: decision={em['decision']}, mean={em['mean_pilot_effect']:.4f}, "
            f"sham_95_95_floor={em['upper_sham_quantile']}, reasons={em['reasons']}",
            flush=True,
        )
    return summary


def run_study2c_coda_dose_frontier(
    model_name: str,
    runner,
    pairs: List[Dict[str, Any]],
    Q_vis: torch.Tensor,
    pad_id: int,
    dose_fracs: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.25, 0.35),
) -> Dict[str, Any]:
    """Study 2C: ANE-Style Deli-Sliced Coda Dose-Frontier Sweep (0.15R, 0.25R, 0.35R).

    Captures the 8-layer Coda entry state ONCE across all 64 roots, then sweeps 3 physical L2 doses
    by executing ONLY the final 8 layers on the AMD XDNA2 NPU (~15-25s per full 64-root x 4-arm dose!).
    Also runs pinned EvalMath preflight.py at every dose to map the exact dark-fiber vs. sham-tail frontier.
    """
    print(f"\n[{model_name}] === Study 2C: Deli-Sliced 8-Layer Coda Dose-Frontier ({dose_fracs}) ===", flush=True)
    if isinstance(runner, DoryNPURunner):
        coda_pred = lambda s: s.stage == "loop_exit" and s.loop_idx == 1
        coda_site = SliceSite("loop_exit", -1, 1, "loop_boundary")
    else:
        coda_pred = lambda s: s.stage == "recurrent" and s.loop_idx == 1 and s.layer_idx == 13 and s.sublayer == "resid_post"
        coda_site = SliceSite("recurrent", 13, 1, "resid_post")

    t_cap0 = time.perf_counter()
    cached_chunks = []
    for c0 in range(0, len(pairs), 16):
        sub = pairs[c0 : c0 + 16]
        c_ids = _pad_batch_right_aligned([p["clean_ids"] for p in sub], pad_id)
        d_ids = _pad_batch_right_aligned([p["donor_ids"] for p in sub], pad_id)
        hc = DeliHookBus()
        hc.add_capture(coda_pred, last_token_only=False)
        l_clean = runner.forward(c_ids, n_loops=2, hooks=hc, use_npu=True)[:, -1, :]
        h_cf = hc.captures[coda_site]
        h_c = h_cf[:, -1, :]

        hd = DeliHookBus()
        hd.add_capture(coda_pred, last_token_only=True)
        _ = runner.forward(d_ids, n_loops=2, hooks=hd, use_npu=True)
        h_d = hd.captures[coda_site]

        df = h_d - h_c
        dv = (df @ Q_vis) @ Q_vis.T
        dd = df - dv
        for i, p in enumerate(sub):
            for tid in (p["clean_ans_id"], p["donor_ans_id"]):
                r0 = (tid // 64) * 64
                w_row = runner.store.dequant_matrix_cpu("lm_head.weight", r0, 64)[tid - r0]
                wh = w_row / w_row.norm().clamp(min=1e-8)
                proj = torch.dot(dd[i], wh) * wh
                dd[i] = dd[i] - proj
                dv[i] = dv[i] + proj
        cached_chunks.append((sub, l_clean, h_cf, h_c, df, dd, dv))
    t_cap = time.perf_counter() - t_cap0
    print(f"  Cached all 64 Coda entry states in {t_cap:.1f}s; sweeping {len(dose_fracs)} doses via 8-layer slice...", flush=True)

    frontier: Dict[str, Any] = {"cache_capture_sec": round(t_cap, 2), "doses": {}}
    for frac in dose_fracs:
        tf = time.perf_counter()
        rng = torch.Generator().manual_seed(20261204 + int(frac * 100))
        recs = []
        for sub, l_clean, h_cf, h_c, df, dd, dv in cached_chunks:
            dose = round(frac * float(h_c.norm(dim=-1).mean().item()), 5)
            sham = torch.randn(len(sub), runner.hidden_size, generator=rng)
            outs = {}
            for aname, dvec in (("full", df), ("dark", dd), ("vis", dv), ("sham", sham)):
                hb = DeliHookBus()
                hb.add_intervention(lambda s: True, make_sphere_preserving_patch(dvec, dose_l2=dose, token_index=-1, name=aname))
                hp = hb.emit(coda_site, h_cf.to(torch.bfloat16))
                if isinstance(runner, DoryNPURunner):
                    outs[aname] = runner.forward_output_block_only(hp, use_npu=True)[:, -1, :]
                else:
                    outs[aname] = runner.forward_from_layer(hp, start_layer=14, loop_idx=1, use_npu=True)[:, -1, :]
            for i, p in enumerate(sub):
                cid, did = p["clean_ans_id"], p["donor_ans_id"]
                p0 = float(F.softmax(torch.stack([l_clean[i, cid], l_clean[i, did]]), dim=0)[1].item())
                cc = bool(l_clean[i, cid] > l_clean[i, did])

                def _dp(t: torch.Tensor) -> float:
                    return float(F.softmax(torch.stack([t[i, cid], t[i, did]]), dim=0)[1].item()) - p0

                recs.append(
                    {
                        "unit_id": p["unit_id"],
                        "cc": cc,
                        "ef": _dp(outs["full"]),
                        "ed": _dp(outs["dark"]),
                        "ev": _dp(outs["vis"]),
                        "es": _dp(outs["sham"]),
                        "ff": bool(outs["full"][i, did] > outs["full"][i, cid]) and cc,
                        "fd": bool(outs["dark"][i, did] > outs["dark"][i, cid]) and cc,
                        "fv": bool(outs["vis"][i, did] > outs["vis"][i, cid]) and cc,
                        "fs": bool(outs["sham"][i, did] > outs["sham"][i, cid]) and cc,
                    }
                )
        dt = time.perf_counter() - tf

        def _run_em(key: str, tag: str) -> Dict[str, Any]:
            return evalmath_preflight(
                {
                    "schema_version": 1,
                    "experiment_id": f"{model_name}_coda_{tag}_frac{int(frac*100)}",
                    "independent_unit": "task_prompt_root_within_pretrained_checkpoint",
                    "alpha": "0.05",
                    "planned_comparisons": 3,
                    "confirm_units_planned": 128,
                    "scientific_min_effect": "0.05",
                    "target_effect": "0.15",
                    "measurement_resolution": "0.005",
                    "sham_quantile": "0.95",
                    "sham_confidence": "0.95",
                    "pilot_from_development_only": True,
                    "heldout_sealed": True,
                    "units_independent": True,
                    "pilot": [
                        {
                            "unit_id": r["unit_id"],
                            "paired_effect": f"{max(-1.0, min(1.0, r[key])):.6f}",
                            "sham_effects": [f"{max(-1.0, min(1.0, r['es'])):.6f}"],
                        }
                        for r in recs
                    ],
                }
            )

        em_dark = _run_em("ed", "dark")
        em_full = _run_em("ef", "full")
        em_vis = _run_em("ev", "vis")
        row = {
            "dose_frac_R": frac,
            "elapsed_sec": round(dt, 2),
            "mean_dp": {
                "full": round(float(np.mean([r["ef"] for r in recs])), 5),
                "dark": round(float(np.mean([r["ed"] for r in recs])), 5),
                "vis": round(float(np.mean([r["ev"] for r in recs])), 5),
                "sham": round(float(np.mean([r["es"] for r in recs])), 5),
                "sham_abs_mean": round(float(np.mean([abs(r["es"]) for r in recs])), 5),
            },
            "flips": {
                "denom": sum(1 for r in recs if r["cc"]),
                "full": sum(1 for r in recs if r["ff"]),
                "dark": sum(1 for r in recs if r["fd"]),
                "vis": sum(1 for r in recs if r["fv"]),
                "sham": sum(1 for r in recs if r["fs"]),
            },
            "evalmath_dark": em_dark,
            "evalmath_full": em_full,
            "evalmath_vis": em_vis,
        }
        frontier["doses"][f"frac_{int(frac*100)}"] = row
        print(
            f"  frac={frac:.2f}R ({dt:.1f}s): dp full={row['mean_dp']['full']:+.4f} dark={row['mean_dp']['dark']:+.4f} "
            f"vis={row['mean_dp']['vis']:+.4f} |sham|={row['mean_dp']['sham_abs_mean']:.4f} | "
            f"flips full={row['flips']['full']} dark={row['flips']['dark']} vis={row['flips']['vis']} sham={row['flips']['sham']} | "
            f"EM_dark={em_dark['decision']} (95/95_floor={em_dark['upper_sham_quantile']:.4f})",
            flush=True,
        )
    return frontier


def run_study3_ink_bpd06_factor_flow(
    model_name: str,
    runner,
    pair: Dict[str, Any],
    bpd_repo: Path,
) -> Dict[str, Any]:
    """Study 3: Wire live NPU deli-slice captures directly into BPD's INK-BPD-06 factor_flow.py!"""
    print(f"\n[{model_name}] === Study 3: Live INK-BPD-06 Component-to-Next-Loop-Reader Audit ===", flush=True)
    if str(bpd_repo) not in sys.path:
        sys.path.insert(0, str(bpd_repo))
    from mechinterp.bpd.components import TiedComponentLinear
    from mechinterp.bpd.experiments.inkling_component_flow.factor_flow import (
        ExecutionSite,
        ReaderSpec,
        clean_target_writes,
        component_direction_patch,
        component_reader_flow,
        patch_reader_audit,
        to_jsonable,
    )

    # Pick a recurrent physical layer near the end of the recurrent block whose mlp.down_proj writes into next-loop Q-reader!
    if isinstance(runner, DoryNPURunner):
        src_layer = runner.n_input + runner.n_recurrent - 1  # physical layer 27 (last recurrent block!)
        rdr_layer = runner.n_input                           # physical layer 8 (first recurrent block on loop 1!)
        eps = 1e-6
    else:
        src_layer = runner.num_layers - 1  # physical layer 21 (last layer of loop 0!)
        rdr_layer = 0                      # physical layer 0 of loop 1!
        eps = runner.rms_eps

    w_name = f"model.layers.{src_layer}.mlp.down_proj.weight"
    q_name = f"model.layers.{rdr_layer}.self_attn.q_proj.weight"

    # Capture live NPU deli-slice tensors on clean & donor prompts!
    def _capture_pair_states(ids_list: List[int]) -> Dict[str, torch.Tensor]:
        ids_t = torch.tensor([ids_list], dtype=torch.long)
        hbus = DeliHookBus()
        hbus.add_capture(
            lambda s: (
                (s.layer_idx == src_layer and s.loop_idx == 0 and s.sublayer in ("resid_mid", "mlp_out", "resid_post"))
                or (s.stage == "loop_exit" and s.loop_idx == 0)
            ),
            last_token_only=True,
        )
        _ = runner.forward(ids_t, n_loops=2, hooks=hbus, use_npu=True)
        return {f"{s.stage}:{s.layer_idx}:{s.loop_idx}:{s.sublayer}": v[0] for s, v in hbus.captures.items()}

    cap_c = _capture_pair_states(pair["clean_ids"])
    cap_d = _capture_pair_states(pair["donor_ids"])

    # Dequantize the physical recurrent writer matrix W [H, intermediate] and build a rank-16 SVD TiedComponentLinear!
    W_down = runner.store.dequant_matrix_cpu(w_name).to(torch.float64)  # [H, inter]
    # Construct exact pre-weight input x for clean & donor directly from layer's mlp_in!
    # For exact closure on TiedComponentLinear, use captured resid_mid mapped through gate/up on CPU float64:
    sc = runner.store.scalars
    pfx = f"model.layers.{src_layer}"
    W_gate = runner.store.dequant_matrix_cpu(f"{pfx}.mlp.gate_proj.weight").to(torch.float64)
    W_up = runner.store.dequant_matrix_cpu(f"{pfx}.mlp.up_proj.weight").to(torch.float64)

    def _compute_mlp_in(h_mid: torch.Tensor) -> torch.Tensor:
        hm = h_mid.to(torch.float64)
        if isinstance(runner, DoryNPURunner):
            g = (hm @ W_gate.T) * (sc[f"{pfx}.mlp.suv_gate"].double() * runner.suv_scale)
            u = (hm @ W_up.T) * (sc[f"{pfx}.mlp.suv_up"].double() * runner.suv_scale)
            v = F.silu(g) * u
            return v * torch.rsqrt(v.pow(2).sum() + 1e-6)
        else:
            w_n = sc[f"{pfx}.post_attention_layernorm.weight"].double()
            hm_n = hm * torch.rsqrt(hm.pow(2).mean() + runner.rms_eps) * w_n
            return F.silu(hm_n @ W_gate.T) * (hm_n @ W_up.T)

    x_clean = _compute_mlp_in(cap_c[f"recurrent:{src_layer}:0:resid_mid"])
    x_donor = _compute_mlp_in(cap_d[f"recurrent:{src_layer}:0:resid_mid"])
    y_clean_obs = x_clean @ W_down.T
    y_donor_obs = x_donor @ W_down.T

    # Top-16 randomized SVD factorization into BPD TiedComponentLinear (exact residual DeltaW preserved!)
    C = 16
    g = torch.Generator().manual_seed(7)
    Omega = torch.randn(W_down.shape[1], C + 8, dtype=torch.float64, generator=g)
    Y_s = W_down @ Omega
    Q_s, _ = torch.linalg.qr(Y_s)
    B_s = Q_s.T @ W_down
    Ub, Sb, Vhb = torch.linalg.svd(B_s, full_matrices=False)
    U_svd = (Q_s @ Ub[:, :C])  # [H, C]
    V_svd = Vhb[:C, :]         # [C, inter]
    S_svd = Sb[:C]

    # Create genuine BPD TiedComponentLinear wrapping W_down!
    target_linear = torch.nn.Linear(W_down.shape[1], W_down.shape[0], bias=False, dtype=torch.float64)
    with torch.no_grad():
        target_linear.weight.copy_(W_down)
    bpd_mod = TiedComponentLinear(target_linear, c=C, init_svd=False)
    with torch.no_grad():
        # Convention in BPD: W_target = (V @ U)^T + delta_W -> V: [inter, C], U: [C, H]
        bpd_mod.V = torch.nn.Parameter((V_svd * S_svd.sqrt().unsqueeze(1)).T.contiguous())
        bpd_mod.U = torch.nn.Parameter((U_svd.T * S_svd.sqrt().unsqueeze(1)).contiguous())

    # Build ReaderSpec from real next-loop Q-projection rows (first 4 head query directions!)
    W_q = runner.store.dequant_matrix_cpu(q_name)[:4, :].to(torch.float64)  # [4, H]
    rms_scale = (
        sc[f"model.layers.{rdr_layer}.input_layernorm.weight"].double()
        if isinstance(runner, NanbeigeNPURunner)
        else None
    )

    site_c = ExecutionSite(
        root_id=pair["unit_id"],
        checkpoint_id=f"{model_name}_q4_1_xdna2",
        example_id="clean",
        token_index=len(pair["clean_ids"]) - 1,
        loop_index=0,
        physical_layer=src_layer + 1,
        module_name=w_name,
        step_kind="depth",
    )
    site_rdr = ExecutionSite(
        root_id=pair["unit_id"],
        checkpoint_id=f"{model_name}_q4_1_xdna2",
        example_id="clean",
        token_index=len(pair["clean_ids"]) - 1,
        loop_index=1,
        physical_layer=rdr_layer + 1,
        module_name=q_name,
        step_kind="depth",
    )
    reader = ReaderSpec(
        site=site_rdr,
        reader_ids=("Q_row0", "Q_row1", "Q_row2", "Q_row3"),
        queries=W_q,
        eps=eps,
        rms_scale=rms_scale,
    )

    # Exact INK-BPD-06 ledger extraction & component-to-reader flow!
    ledger_c = clean_target_writes(bpd_mod, x_clean, y_clean_obs, site_c)
    block2 = cap_c[f"recurrent:{src_layer}:0:resid_mid"].double()
    block3 = cap_c[f"recurrent:{src_layer}:0:resid_post"].double()
    other_writes = block3 - y_clean_obs
    flow = component_reader_flow(ledger_c, reader, block2, block3, other_writes)

    # Pick strongest signed component for Q_row0 and run exact finite boundary-edit audit!
    q0_derivs = [float(flow["gap_derivative_per_write"][0, c].item()) for c in range(C)]
    top_c = int(np.argmax([abs(v) for v in q0_derivs]))
    dose = float(0.1 * block3.norm().item())
    delta = component_direction_patch(ledger_c, component=top_c, dose=dose, orientation=-1)
    audit = patch_reader_audit(reader, block2, block3, delta, max_dose=dose * 1.05, source_site=site_c)

    # Also check signed role flip between clean and donor for top_c!
    site_d = ExecutionSite(
        root_id=pair["unit_id"],
        checkpoint_id=f"{model_name}_q4_1_xdna2",
        example_id="donor",
        token_index=len(pair["donor_ids"]) - 1,
        loop_index=0,
        physical_layer=src_layer + 1,
        module_name=w_name,
        step_kind="depth",
    )
    ledger_d = clean_target_writes(bpd_mod, x_donor, y_donor_obs, site_d)
    act_c = float(ledger_c.component_activations[top_c].item())
    act_d = float(ledger_d.component_activations[top_c].item())

    out = {
        "schema": flow["schema"],
        "writer_module": w_name,
        "reader_module": q_name,
        "n_svd_components": C,
        "native_output_max_abs_error": float(ledger_c.native_output_max_abs_error),
        "observed_block_max_abs_error": float(flow["observed_block_max_abs_error"]),
        "factor_block_max_abs_error": float(flow["factor_block_max_abs_error"]),
        "projection_shares_valid": bool(flow["projection_shares_valid"]),
        "projection_share_sum": float(flow["projection_share_sum"]) if flow["projection_share_sum"] is not None else None,
        "top_component_idx": top_c,
        "top_component_q0_gap_deriv": round(float(q0_derivs[top_c]), 6),
        "top_component_clean_activation": round(act_c, 5),
        "top_component_donor_activation": round(act_d, 5),
        "finite_patch_dose_l2": round(dose, 5),
        "finite_audit_summary": {
            "dose_l2": float(audit["dose_l2"]),
            "radius_before": float(audit["radius_before"]),
            "radius_after": float(audit["radius_after"]),
            "predicted_gap_change": to_jsonable(audit["predicted_gap_change"]),
            "actual_gap_change": to_jsonable(audit["actual_gap_change"]),
            "gap_linearization_residual": to_jsonable(audit["gap_linearization_residual"]),
            "actual_beta3_change": to_jsonable(audit["actual_beta3_change"]),
            "route_delta_l2": to_jsonable(audit["route_delta"].norm(dim=-1)),
            "content_delta_l2": to_jsonable(audit["content_delta"].norm(dim=-1)),
            "interaction_delta_l2": to_jsonable(audit["interaction_delta"].norm(dim=-1)),
            "decomposition_max_abs_error": float(audit["decomposition_max_abs_error"]),
        },
    }
    print(
        f"  INK-BPD-06 closure: output_err={out['native_output_max_abs_error']:.2e}, "
        f"block_err={out['factor_block_max_abs_error']:.2e}, top_comp=c{top_c} "
        f"(d_gap={out['top_component_q0_gap_deriv']:+.5f}, act_clean={act_c:+.3f}, act_donor={act_d:+.3f})",
        flush=True,
    )
    return out


def run_full_bpd_npu_suite(
    model_key: str,
    model_dir: Path,
    out_json: Path,
    bpd_repo: Path = Path(os.environ.get("BPD_REPO_DIR", "./BPD")),
) -> Dict[str, Any]:
    print(f"\n============================================================", flush=True)
    print(f"RUNNING FULL DELI-SLICED AMD XDNA2 NPU BPD SUITE: {model_key}", flush=True)
    print(f"============================================================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    pairs = _build_64_independent_prompt_pairs(tokenizer)
    print(f"[{model_key}] Verified {len(pairs)} independent minimal-pair roots (domains: {sorted(set(p['domain'] for p in pairs))})", flush=True)

    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    t_load = time.perf_counter()
    if model_key == "dory":
        runner = DoryNPURunner(model_dir, backend=backend, use_npu=True)
    elif model_key == "nanbeige":
        runner = NanbeigeNPURunner(model_dir, backend=backend, use_npu=True)
    else:
        raise ValueError(f"Unknown model_key: {model_key}")
    load_sec = time.perf_counter() - t_load
    print(f"[{model_key}] Loaded Q4_1 NPU resident BOs in {load_sec:.2f}s", flush=True)

    try:
        study0 = run_study0_parity_and_speed(
            model_key, runner, tokenizer, [p["clean_prompt"] for p in pairs[:4]]
        )
        print(f"[{model_key}] Computing top-64 lm_head visible subspace basis (randomized SVD)...", flush=True)
        Q_vis = _compute_visible_subspace_basis(runner, rank=64)
        study1 = run_study1_elastic_loops_and_dark_fiber(model_key, runner, pairs, Q_vis, pad_id)
        study2 = run_study2_causal_dark_fiber_and_evalmath(model_key, runner, pairs, Q_vis, pad_id)
        study2b = run_study2b_coda_and_multitok_contrast(model_key, runner, pairs, Q_vis, pad_id)
        study2c = run_study2c_coda_dose_frontier(model_key, runner, pairs, Q_vis, pad_id)
        study3 = run_study3_ink_bpd06_factor_flow(model_key, runner, pairs[0], bpd_repo)

        final_stats = backend.stats()
        report = {
            "schema": "npu-deli-bpd-study/v1",
            "model_key": model_key,
            "repo_id": runner.store.manifest["repo_id"],
            "arch": runner.store.manifest["arch"],
            "hardware": {
                "accelerator": "AMD Ryzen AI 9 365 XDNA2 Strix Point NPU (aie2p, 32 cores)",
                "xclbins": ["dequant.xclbin (Q4_1->BF16)", "mm.xclbin (BF16xBF16+SiLU)"],
                "load_seconds": round(load_sec, 2),
                "total_npu_dispatches": final_stats,
            },
            "quant_manifest_stats": runner.store.manifest["quant_stats"],
            "study0_parity_and_speed": study0,
            "study1_elastic_loops_dark_fiber": study1,
            "study2_causal_dark_fiber_64roots": study2,
            "study2b_coda_and_multitok_contrast": study2b,
            "study2c_coda_dose_frontier": study2c,
            "study3_ink_bpd06_factor_flow": study3,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[{model_key}] Saved full study JSON -> {out_json}", flush=True)
        return report
    finally:
        runner.close()
        backend.close()
