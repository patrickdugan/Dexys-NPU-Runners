"""CLI entrypoint for the ANE-inspired Deli-Sliced AMD XDNA2 NPU Runner (Dory & Nanbeige)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from npu_deli.bpd_deli_experiments import run_full_bpd_npu_suite
from npu_deli.converter import DEFAULT_MODELS_ROOT, MODEL_SPECS, convert_model
from npu_deli.dory_runner import DoryNPURunner
from npu_deli.nanbeige_runner import NanbeigeNPURunner
from npu_deli.xdna2_backend import Xdna2DeliBackend


def _resolve_model_dir(model_key: str, model_dir: Path | None) -> Path:
    if model_dir is not None:
        return model_dir
    return DEFAULT_MODELS_ROOT / MODEL_SPECS[model_key]["dir_name"]


def _load_runner(model_key: str, model_dir: Path, use_npu: bool = True):
    backend = Xdna2DeliBackend(lm_head_xclbin=None) if use_npu else None
    if model_key == "dory":
        return backend, DoryNPURunner(model_dir, backend=backend, use_npu=use_npu)
    if model_key == "nanbeige":
        return backend, NanbeigeNPURunner(model_dir, backend=backend, use_npu=use_npu)
    raise ValueError(f"Unsupported model: {model_key}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="npu-deli", description="AMD XDNA2 Deli-Sliced NPU Runner for Dory & Nanbeige")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Stream-convert HuggingFace BF16 safetensors -> Q4_1 NPU checkpoint")
    p_conv.add_argument("model", choices=["dory", "nanbeige", "all"])
    p_conv.add_argument("--out-dir", type=Path, default=None)
    p_conv.add_argument("--force", action="store_true")

    p_gen = sub.add_parser("generate", help="Run greedy text generation on AMD XDNA2 NPU")
    p_gen.add_argument("model", choices=["dory", "nanbeige"])
    p_gen.add_argument("--prompt", type=str, required=True)
    p_gen.add_argument("--max-tokens", type=int, default=32)
    p_gen.add_argument("--loops", type=int, default=2)
    p_gen.add_argument("--kv-mode", choices=["per_loop", "last_loop"], default="per_loop")
    p_gen.add_argument("--model-dir", type=Path, default=None)
    p_gen.add_argument("--cpu", action="store_true")

    p_bpd = sub.add_parser("bpd-study", help="Run full BPD + ANE deli-slicing NPU study (Studies 0-3 + EvalMath)")
    p_bpd.add_argument("model", choices=["dory", "nanbeige", "all"])
    p_bpd.add_argument("--out-dir", type=Path, default=Path("results"))
    p_bpd.add_argument("--model-dir", type=Path, default=None)

    args = ap.parse_args()

    if args.cmd == "convert":
        targets = ["dory", "nanbeige"] if args.model == "all" else [args.model]
        for k in targets:
            convert_model(k, out_dir=args.out_dir if len(targets) == 1 else None, force=args.force)
        return

    if args.cmd == "generate":
        mdir = _resolve_model_dir(args.model, args.model_dir)
        tok = AutoTokenizer.from_pretrained(str(mdir))
        backend, runner = _load_runner(args.model, mdir, use_npu=not args.cpu)
        try:
            ids = torch.tensor([tok.encode(args.prompt, add_special_tokens=True)], dtype=torch.long)
            eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
            t0 = time.perf_counter()
            if isinstance(runner, DoryNPURunner):
                out_ids = runner.generate_greedy(ids, max_new_tokens=args.max_tokens, n_loops=args.loops, eos_token_ids=eos_ids, kv_mode=args.kv_mode)
            else:
                out_ids = runner.generate_greedy(ids, max_new_tokens=args.max_tokens, n_loops=args.loops, eos_token_ids=eos_ids)
            dt = time.perf_counter() - t0
            print(f"Prompt: {args.prompt}")
            print(f"Output ({len(out_ids)} tok in {dt:.2f}s, {len(out_ids)/max(dt,1e-6):.2f} tok/s): {tok.decode(out_ids, skip_special_tokens=True)}")
            if backend is not None:
                print("NPU Stats:", backend.stats())
        finally:
            runner.close()
            if backend is not None:
                backend.close()
        return

    if args.cmd == "bpd-study":
        targets = ["dory", "nanbeige"] if args.model == "all" else [args.model]
        for k in targets:
            mdir = _resolve_model_dir(k, args.model_dir if len(targets) == 1 else None)
            run_full_bpd_npu_suite(k, mdir, args.out_dir / f"{k}_bpd_npu_study.json")
        return


if __name__ == "__main__":
    main()
