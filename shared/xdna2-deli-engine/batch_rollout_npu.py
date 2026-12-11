#!/usr/bin/env python3
"""High-Throughput Batched Parallel Rollout CLI for Dory 1.0-4B & Nanbeige 4.2-3B on AMD XDNA2 NPU.

Fills mm_rtm2_glu.xclbin's 64..512-row AIE2P tiles with parallel trajectories or distinct prompts
(0 MiB GPU VRAM, C++ AVX2 fused RoPE/KV/GQA + streaming BF16 lm_head top-k) to achieve 100-350+ tok/s.

Examples:
  # 128 parallel sampled rollouts from one prompt on Dory (prefix-shared, 0 MiB VRAM):
  python batch_rollout_npu.py --model dory --model-dir /path/to/dory-1.0-4b-npu \
      --prompt "Explain how a bicycle stays upright." --batch 128 --tokens 64 --temperature 0.8

  # Distinct variable-length prompts from a JSONL or text file (one prompt per line):
  python batch_rollout_npu.py --model nanbeige --model-dir /path/to/nanbeige-4.2-3b-npu \
      --prompts-file prompts.txt --loops 2 --tokens 64 --out rollouts.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from transformers import AutoTokenizer
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host
from npu_deli.basil_runner import BASIL_BATCHED_MODES, BasilNPURunner
from npu_deli.dory_runner import DoryNPURunner
from npu_deli.nanbeige_runner import NanbeigeNPURunner


def format_prompt(tok, prompt: str, raw: bool) -> List[int]:
    if raw:
        return tok.encode(prompt, add_special_tokens=False)
    msgs = [{"role": "user", "content": prompt}]
    try:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok.encode(txt, add_special_tokens=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Batched Parallel Rollouts (B=1..512) on AMD XDNA2 NPU")
    ap.add_argument("--model", choices=["dory", "nanbeige", "nanbeige4.2", "nanbeige4.3", "basil", "basil-tsd"], required=True)
    ap.add_argument("--model-dir", type=Path, required=True, help="NPU checkpoint folder (or .gguf file for Nanbeige)")
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional tokenizer folder when passing a .gguf file")
    ap.add_argument("--prompt", default="", help="Single prompt replicated --batch times (prefix-shared)")
    ap.add_argument("--prompts-file", type=Path, default=None, help="File with one prompt per line (or JSONL with 'prompt' key)")
    ap.add_argument("--batch", type=int, default=128, help="Parallel streams / Basil slots (default: 128; recommended 8-16 for Basil)")
    ap.add_argument("--loops", type=int, default=None, help="Recurrent loops (default: 4 for Basil, 2 for Dory/Nanbeige)")
    ap.add_argument("--tokens", type=int, default=64, help="Max new tokens per stream")
    ap.add_argument("--basil-batched-mode", choices=list(BASIL_BATCHED_MODES), default="eb_t030", help="Basil DUO continuous-batching mode")
    ap.add_argument("--no-think", action="store_true", help="Disable <think> block (Basil-1B)")
    ap.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 = greedy)")
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw", action="store_true", help="Skip chat template")
    ap.add_argument("--pmode", default="turbo", help="XDNA2 NPU power mode (default: turbo)")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSONL path to save all completions")
    args = ap.parse_args()

    configure_low_cpu_host(1)
    from npu_deli.converter import MODEL_SPECS
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=args.pmode)

    if args.model in ("basil", "basil-tsd"):
        runner = BasilNPURunner(args.model_dir, backend=backend, fast_mode=True)
        if args.prompts_file is not None:
            prompts: List[str] = []
            for line in args.prompts_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                prompts.append(json.loads(line)["prompt"] if line.startswith("{") else line)
            bs = min(args.batch, len(prompts))
        else:
            p = args.prompt or "Solve for x: 3x^2 - 7x + 2 = 0. Show your steps."
            bs = args.batch
            prompts = [p] * bs
        decoded, bstats = runner.generate_batched(
            prompts,
            max_new_tokens=args.tokens,
            mode=args.basil_batched_mode,
            bs=bs,
            n_loops=args.loops,
            think=not args.no_think,
            seed=args.seed,
        )
        print(
            f"[{args.model}] DUO Batched bs={bstats.bs} ({bstats.mode}) | {bstats.n_prompts} prompts | "
            f"{bstats.total_tokens} tok | sys={bstats.sys_tps:.2f} tok/s | "
            f"steady={bstats.steady_sys_tps:.2f} tok/s ({bstats.per_req_tps:.2f}/req) | "
            f"TPF={bstats.tpf:.2f} | fwds={bstats.forward_passes} | 0 MiB GPU VRAM",
            flush=True,
        )
        for i in range(min(3, len(decoded))):
            print(f"  [{i}] {decoded[i].strip().replace(chr(10), ' ')[:140]}", flush=True)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as f:
                for i, (p_txt, comp) in enumerate(zip(prompts, decoded)):
                    f.write(json.dumps({"index": i, "prompt": p_txt, "completion": comp}, ensure_ascii=False) + "\n")
            print(f"Saved {len(decoded)} rollouts to {args.out}", flush=True)
        runner.close()
        backend.close()
        return

    tok_src = args.tokenizer_dir or (args.model_dir if args.model_dir.is_dir() else MODEL_SPECS[args.model]["repo_id"])
    tok = AutoTokenizer.from_pretrained(str(tok_src))
    cls = DoryNPURunner if args.model == "dory" else NanbeigeNPURunner
    runner = cls(args.model_dir, backend=backend, fast_mode=True)

    prefix_shared = False
    if args.prompts_file is not None:
        prompts: List[str] = []
        for line in args.prompts_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                prompts.append(json.loads(line)["prompt"])
            else:
                prompts.append(line)
        prompts_ids = [format_prompt(tok, p, args.raw) for p in prompts]
    else:
        p = args.prompt or "Write a short paragraph explaining how a bicycle stays upright while moving."
        prompts = [p] * args.batch
        p_ids = format_prompt(tok, p, args.raw)
        prompts_ids = [p_ids] * args.batch
        prefix_shared = True

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else None

    outs, stats = runner.generate_batched(
        prompts_ids,
        max_new_tokens=args.tokens,
        n_loops=args.loops,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        pad_token_id=pad_id,
        eos_token_ids=eos_ids,
        seed=args.seed,
        prefix_shared=prefix_shared,
    )

    decoded = [tok.decode(ids, skip_special_tokens=True) for ids in outs]
    print(
        f"[{args.model}] B={stats['batch_size']} | "
        f"DECODE={stats['decode_tps_aggregate']:.1f} tok/s ({stats['decode_tps_per_stream']:.2f} tok/s/stream, {stats['ms_per_step']:.1f} ms/step) | "
        f"prefill={stats['prefill_s']*1e3:.0f} ms | 0 MiB GPU VRAM",
        flush=True,
    )
    for i in range(min(3, len(decoded))):
        print(f"  [{i}] {decoded[i].strip().replace(chr(10), ' ')[:140]}", flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for i, (p_txt, comp) in enumerate(zip(prompts, decoded)):
                f.write(json.dumps({"index": i, "prompt": p_txt, "completion": comp}, ensure_ascii=False) + "\n")
        print(f"Saved {len(decoded)} rollouts to {args.out}", flush=True)

    runner.close()
    backend.close()


if __name__ == "__main__":
    main()
