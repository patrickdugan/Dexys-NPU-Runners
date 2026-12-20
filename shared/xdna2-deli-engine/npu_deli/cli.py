"""CLI entrypoint for the ANE-inspired Deli-Sliced AMD XDNA2 NPU Runner (Dory, Nanbeige, Basil, Qwen3-Embed & Theta)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from npu_deli.aleph_runner import AlephNPURunner
from npu_deli.basil_runner import BASIL_BATCHED_MODES, BASIL_DECODE_PRESETS, BasilNPURunner
from npu_deli.bpd_deli_experiments import run_full_bpd_npu_suite
from npu_deli.converter import DEFAULT_MODELS_ROOT, MODEL_SPECS, convert_model
from npu_deli.dory_runner import DoryNPURunner
from npu_deli.hrm_text_runner import HrmTextNPURunner
from npu_deli.huginn_runner import HuginnNPURunner
from npu_deli.nanbeige_runner import NanbeigeNPURunner
from npu_deli.nemotron35_embed_runner import Nemotron35EmbedNPURunner
from npu_deli.qwen3_embed_runner import Qwen3EmbeddingNPURunner
from npu_deli.theta_runner import ThetaNPURunner
from npu_deli.xdna2_backend import Xdna2DeliBackend


def _resolve_model_dir(model_key: str, model_dir: Path | None) -> Path:
    if model_dir is not None:
        return model_dir
    return DEFAULT_MODELS_ROOT / MODEL_SPECS[model_key]["dir_name"]


def _load_runner(model_key: str, model_dir: Path, use_npu: bool = True, fast_mode: bool = True):
    backend = Xdna2DeliBackend(lm_head_xclbin=None) if use_npu else None
    arch = MODEL_SPECS[model_key]["arch"]
    if arch == "dory":
        return backend, DoryNPURunner(model_dir, backend=backend, use_npu=use_npu, fast_mode=fast_mode)
    if arch == "huginn":
        return backend, HuginnNPURunner(model_dir, backend=backend, use_npu=use_npu, fast_mode=fast_mode)
    if arch == "aleph":
        return backend, AlephNPURunner(model_dir, backend=backend, use_npu=use_npu, fast_mode=fast_mode)
    if arch == "hrm_text":
        return backend, HrmTextNPURunner(model_dir, backend=backend, use_npu=use_npu, fast_mode=fast_mode)
    if arch == "nanbeige":
        return backend, NanbeigeNPURunner(model_dir, backend=backend, use_npu=use_npu, fast_mode=fast_mode)
    if arch == "basil":
        return backend, BasilNPURunner(model_dir, backend=backend, use_npu=use_npu, fast_mode=fast_mode)
    if arch == "qwen3_embed":
        return backend, Qwen3EmbeddingNPURunner(model_dir, backend=backend, use_npu=use_npu, fast_mode=fast_mode)
    if arch == "nemotron35_embed":
        return backend, Nemotron35EmbedNPURunner(model_dir, backend=backend, use_npu=use_npu, fast_mode=fast_mode)
    if arch == "theta":
        return backend, ThetaNPURunner(model_dir, backend=backend, use_npu=use_npu, fast_mode=fast_mode)
    raise ValueError(f"Unsupported model: {model_key}")


def main() -> None:
    model_choices = list(MODEL_SPECS.keys())
    ap = argparse.ArgumentParser(prog="npu-deli", description="AMD XDNA2 Deli-Sliced NPU Runner (Dory, Nanbeige, Basil, Qwen3-Embed & Theta)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Stream-convert HuggingFace BF16 safetensors -> Q4_1 NPU checkpoint")
    p_conv.add_argument("model", choices=model_choices + ["all"])
    p_conv.add_argument("--out-dir", type=Path, default=None)
    p_conv.add_argument("--local-dir", type=Path, default=None, help="Convert offline from a local HF checkpoint folder")
    p_conv.add_argument("--force", action="store_true")

    p_gen = sub.add_parser("generate", help="Run text generation on AMD XDNA2 NPU")
    p_gen.add_argument("model", choices=model_choices)
    p_gen.add_argument("--prompt", type=str, required=True)
    p_gen.add_argument("--max-tokens", type=int, default=64)
    p_gen.add_argument("--loops", type=int, default=None, help="Recurrent loops (default: 4 for Basil, 2 for Dory/Nanbeige)")
    p_gen.add_argument("--kv-mode", choices=["per_loop", "last_loop", "compress_anchor", "compress_anchor4"], default="per_loop")
    p_gen.add_argument("--basil-mode", choices=sorted(BASIL_DECODE_PRESETS.keys()), default="gated_of")
    p_gen.add_argument("--batch-size", type=int, default=1, help=">1 uses Continuous Batched DUO engine (Basil-1B)")
    p_gen.add_argument("--batched-mode", choices=list(BASIL_BATCHED_MODES), default="eb_t030", help="Basil continuous-batching mode")
    p_gen.add_argument("--steps-per-block", type=int, default=None, help="Passes per 32-tok block (Basil ancestral mode)")
    p_gen.add_argument("--temperature", type=float, default=None, help="Sampling temperature (Basil ancestral / res)")
    p_gen.add_argument("--top-p", type=float, default=None, help="Nucleus top-p (Basil ancestral / res)")
    p_gen.add_argument("--gamma", type=float, default=None, help="Entropy budget gamma (Basil res mode)")
    p_gen.add_argument("--min-shift", type=int, default=None, help="Minimum rolling prefix shift (Basil res mode)")
    p_gen.add_argument("--no-think", action="store_true", help="Disable <think> block (Basil-1B)")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--model-dir", type=Path, default=None, help="NPU checkpoint folder (or .gguf file for Nanbeige)")
    p_gen.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional tokenizer folder when passing a .gguf file")
    p_gen.add_argument("--cpu", action="store_true")

    p_bpd = sub.add_parser("bpd-study", help="Run full BPD + ANE deli-slicing NPU study (Studies 0-3 + EvalMath)")
    p_bpd.add_argument("model", choices=["dory", "nanbeige", "all"])
    p_bpd.add_argument("--out-dir", type=Path, default=Path("results"))
    p_bpd.add_argument("--model-dir", type=Path, default=None)

    p_emb = sub.add_parser("embed", help="Compute text/multimodal embeddings on AMD XDNA2 NPU (Qwen3-Embed / Nemotron-3.5-Embed)")
    p_emb.add_argument(
        "model",
        choices=["qwen3-embed-8b", "nemotron-3.5-embed-1b", "nemotron-3.5-embed-8b", "nemotron-3-embed-1b", "nemotron-3-embed-8b"],
        default="nemotron-3.5-embed-1b",
        nargs="?",
    )
    p_emb.add_argument("--text", action="append", default=[], help="Text to embed (repeatable)")
    p_emb.add_argument("--image", action="append", default=[], help="Image path/URL to embed (Nemotron 3.5 Embed, repeatable)")
    p_emb.add_argument("--prefix", type=str, default=None, help="Retrieval prefix (e.g. 'query:' or 'passage:' for Nemotron 3.5 Embed)")
    p_emb.add_argument("--instruct", type=str, default=None, help="Optional instruction prefix (Qwen3-Embed)")
    p_emb.add_argument("--dim", type=int, default=None, help="Optional Matryoshka output dim")
    p_emb.add_argument("--model-dir", type=Path, default=None)
    p_emb.add_argument("--stream-layers", action="store_true")
    p_emb.add_argument("--cpu", action="store_true")

    args = ap.parse_args()

    if args.cmd == "convert":
        targets = ["dory", "nanbeige", "basil"] if args.model == "all" else [args.model]
        for k in targets:
            convert_model(
                k,
                out_dir=args.out_dir if len(targets) == 1 else None,
                force=args.force,
                local_dir=args.local_dir if len(targets) == 1 else None,
            )
        return

    if args.cmd == "generate":
        mdir = _resolve_model_dir(args.model, args.model_dir)
        backend, runner = _load_runner(args.model, mdir, use_npu=not args.cpu)
        try:
            if isinstance(runner, BasilNPURunner):
                if args.batch_size > 1:
                    prompts_b = [args.prompt] * args.batch_size
                    texts, bstats = runner.generate_batched(
                        prompts_b,
                        max_new_tokens=args.max_tokens,
                        mode=args.batched_mode,
                        bs=args.batch_size,
                        n_loops=args.loops,
                        think=not args.no_think,
                        seed=args.seed,
                    )
                    print(
                        f"Batched DUO bs={bstats.bs} ({bstats.mode}) | {bstats.n_prompts} prompts | "
                        f"{bstats.total_tokens} tok in {bstats.elapsed_s:.2f}s | sys={bstats.sys_tps:.2f} tok/s | "
                        f"steady={bstats.steady_sys_tps:.2f} tok/s ({bstats.per_req_tps:.2f}/req) | TPF={bstats.tpf:.2f}"
                    )
                    print(f"Sample 0:\n{texts[0]}")
                else:
                    text, stats = runner.generate(
                        args.prompt,
                        mode=args.basil_mode,
                        max_new_tokens=args.max_tokens,
                        think=not args.no_think,
                        n_loops=args.loops,
                        seed=args.seed,
                        steps_per_block=args.steps_per_block,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        gamma=args.gamma,
                        min_shift=args.min_shift,
                    )
                    print(f"Prompt: {args.prompt}")
                    print(
                        f"Output ({stats.tokens} tok in {stats.elapsed_s:.2f}s, {stats.tps:.2f} tok/s e2e, "
                        f"{stats.decode_tps:.2f} tok/s decode, TPF={stats.tpf:.2f}, fwds={stats.forward_passes}):\n{text}"
                    )
            else:
                tok_src = args.tokenizer_dir or (mdir if mdir.is_dir() else MODEL_SPECS[args.model]["repo_id"])
                tok = AutoTokenizer.from_pretrained(str(tok_src))
                ids = torch.tensor([tok.encode(args.prompt, add_special_tokens=True)], dtype=torch.long)
                eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
                loops = args.loops if args.loops is not None else (32 if isinstance(runner, HuginnNPURunner) else 2)
                t0 = time.perf_counter()
                if isinstance(runner, (DoryNPURunner, HuginnNPURunner, AlephNPURunner, HrmTextNPURunner)):
                    out_ids = runner.generate_greedy(ids, max_new_tokens=args.max_tokens, n_loops=loops, eos_token_ids=eos_ids, kv_mode=args.kv_mode)
                else:
                    out_ids = runner.generate_greedy(ids, max_new_tokens=args.max_tokens, n_loops=loops, eos_token_ids=eos_ids)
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

    if args.cmd == "embed":
        mdir = _resolve_model_dir(args.model, args.model_dir)
        arch = MODEL_SPECS[args.model]["arch"]
        backend = Xdna2DeliBackend(lm_head_xclbin=None) if not args.cpu else None
        if arch == "nemotron35_embed":
            runner = Nemotron35EmbedNPURunner(
                mdir,
                backend=backend,
                use_npu=not args.cpu,
                fast_mode=True,
                stream_layers=True if args.stream_layers else None,
            )
            try:
                items = []
                if args.image and args.text and len(args.image) == len(args.text):
                    items = [{"text": t, "image": im} for t, im in zip(args.text, args.image)]
                else:
                    items.extend(args.text)
                    items.extend({"image": im} for im in args.image)
                if not items:
                    raise SystemExit("Provide at least one --text or --image")
                vecs, est = runner.embed(items, prefix=args.prefix, dimensions=args.dim, normalize=True)
                print(
                    f"Embedded {est.num_inputs} item(s) ({est.num_images} img) -> {tuple(vecs.shape)} in {est.elapsed_s:.2f}s "
                    f"({est.tok_per_sec:.1f} tok/s, {est.npu_dispatches} NPU dispatches)"
                )
                for i in range(vecs.shape[0]):
                    print(f"  [{i}] norm={vecs[i].norm().item():.4f} head={[round(x, 4) for x in vecs[i, :6].tolist()]}")
                if vecs.shape[0] >= 2:
                    sim = (vecs @ vecs.T).tolist()
                    print("  cosine similarity:", [[round(x, 4) for x in row] for row in sim])
            finally:
                runner.close()
                if backend is not None:
                    backend.close()
            return

        runner = Qwen3EmbeddingNPURunner(
            mdir,
            backend=backend,
            use_npu=not args.cpu,
            fast_mode=True,
            stream_layers=True if args.stream_layers else None,
        )
        try:
            if not args.text:
                raise SystemExit("Provide at least one --text")
            vecs, est = runner.embed(args.text, instruct=args.instruct, dimensions=args.dim, normalize=True)
            print(
                f"Embedded {est.num_texts} text(s) -> {tuple(vecs.shape)} in {est.elapsed_s:.2f}s "
                f"({est.tok_per_sec:.1f} tok/s, {est.npu_dispatches} NPU dispatches)"
            )
            for i in range(vecs.shape[0]):
                print(f"  [{i}] norm={vecs[i].norm().item():.4f} head={[round(x, 4) for x in vecs[i, :6].tolist()]}")
            if vecs.shape[0] >= 2:
                sim = (vecs @ vecs.T).tolist()
                print("  cosine similarity:", [[round(x, 4) for x in row] for row in sim])
        finally:
            runner.close()
            if backend is not None:
                backend.close()
        return


if __name__ == "__main__":
    main()
