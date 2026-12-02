"""CLI & OpenAI-compatible Server Runner for Bonsai 2 / Bonsai 2.5 on AMD XDNA2 NPU (RAM)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from .converter import (
    FLM_RUNTIME_DIR,
    KNOWN_LOCAL_MODELS,
    MODELS_OUT_DIR,
    REPO_ROOT,
    RUNTIME_CONFIG_DIR,
    convert_bonsai_gguf,
)

FLM_EXE = FLM_RUNTIME_DIR / "flm.exe"
XRT_SMI = Path(r"C:\Windows\System32\AMD\xrt-smi.exe")
PRISM_LLAMA_CLI = Path(os.environ.get("PRISM_LLAMA_CLI", "llama-completion.exe"))
PRISM_LLAMA_SERVER = Path(os.environ.get("PRISM_LLAMA_SERVER", "llama-server.exe"))


def flm_env() -> Dict[str, str]:
    """Environment wiring FLM to our self-contained Bonsai NPU2 models & signed xclbins."""
    env = os.environ.copy()
    # FLM joins FLM_MODEL_PATH + model_root_path ("models") + <folder_name>
    env["FLM_MODEL_PATH"] = str(REPO_ROOT)
    env["FLM_XCLBIN_PATH"] = str(FLM_RUNTIME_DIR)
    ml_path = RUNTIME_CONFIG_DIR / "model_list.json"
    if ml_path.exists():
        env["FLM_CONFIG_PATH"] = str(ml_path)
    # Disable vision tower unconditionally for text-only Bonsai runs
    env["FLM_Q38_VISION"] = "0"
    return env


def resolve_gguf_target(target: str) -> tuple[str, Optional[str]]:
    if target in KNOWN_LOCAL_MODELS:
        return KNOWN_LOCAL_MODELS[target], target
    p = Path(target)
    if p.exists():
        return str(p), None
    raise FileNotFoundError(
        f"Unknown model tag or missing GGUF path: {target}\n"
        f"Known tags: {', '.join(KNOWN_LOCAL_MODELS.keys())}"
    )


def cmd_list(_args: argparse.Namespace) -> int:
    ml_path = RUNTIME_CONFIG_DIR / "model_list.json"
    registered: Dict[str, dict] = {}
    if ml_path.exists():
        d = json.loads(ml_path.read_text(encoding="utf-8"))
        for grp, variants in d.get("models", {}).items():
            if grp.startswith("bonsai"):
                for sz, info in variants.items():
                    registered[f"{grp}:{sz}"] = info

    print("=== Bonsai NPU2 Runner Catalog (AMD Strix Point XDNA2 / RAM) ===")
    print(f"{'Tag':<20} {'GGUF':<8} {'NPU2':<10} {'RAM GiB':<9} {'XCLBIN':<20} {'Source GGUF'}")
    print("-" * 115)
    for tag, gguf in KNOWN_LOCAL_MODELS.items():
        has_gguf = "YES" if Path(gguf).exists() else "MISSING"
        info = registered.get(tag)
        if info:
            qpath = MODELS_OUT_DIR / info["name"] / "model.q4nx"
            has_npu = "READY" if qpath.exists() else "REG-ONLY"
            gib = f"{qpath.stat().st_size / (1024**3):.2f}" if qpath.exists() else "-"
            xcl = info.get("xclbin_folder", "-")
        else:
            has_npu, gib, xcl = "not-conv", "-", "-"
        print(f"{tag:<20} {has_gguf:<8} {has_npu:<10} {gib:<9} {xcl:<20} {Path(gguf).name}")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    targets: List[str] = []
    if args.all:
        targets = [t for t, p in KNOWN_LOCAL_MODELS.items() if Path(p).exists()]
    elif args.series:
        prefix = f"{args.series}:"
        targets = [t for t, p in KNOWN_LOCAL_MODELS.items() if t.startswith(prefix) and Path(p).exists()]
    else:
        targets = args.models

    if not targets:
        print("No models specified. Pass model tags/GGUF paths, --series bonsai-2, or --all.")
        return 1

    for tgt in targets:
        gguf_path, tag = resolve_gguf_target(tgt)
        convert_bonsai_gguf(
            gguf_path,
            tag_override=args.tag or tag,
            storage_dir=Path(args.storage_dir) if args.storage_dir else None,
        )
    return 0


def cmd_validate(_args: argparse.Namespace) -> int:
    res = subprocess.run([str(FLM_EXE), "validate"], env=flm_env())
    if XRT_SMI.exists():
        print("\n=== XRT Device Status ===")
        subprocess.run([str(XRT_SMI), "examine"])
    return res.returncode


def cmd_run(args: argparse.Namespace) -> int:
    cmd = [str(FLM_EXE), "run", args.model, "--ctx-len", str(args.ctx_len)]
    if args.pmode:
        cmd += ["--pmode", args.pmode]
    if args.prompt is not None:
        return _run_single_prompt(args.model, args.prompt, args.ctx_len, args.max_tokens, args.temperature, args.think, args.pmode)
    return subprocess.run(cmd, env=flm_env()).returncode


def _wait_server(port: int, timeout_s: float = 180.0) -> bool:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def _run_single_prompt(
    model: str,
    prompt: str,
    ctx_len: int,
    max_tokens: int,
    temperature: float,
    think: Optional[int],
    pmode: str,
    port: int = 52635,
) -> int:
    cmd = [
        str(FLM_EXE), "serve", model,
        "--port", str(port),
        "--ctx-len", str(ctx_len),
        "--pmode", pmode,
    ]

    log_path = RUNTIME_CONFIG_DIR / f"flm_oneshot_{port}.log"
    RUNTIME_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    log_fp = open(log_path, "w+", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=flm_env(), stdout=log_fp, stderr=subprocess.STDOUT)
    try:
        if not _wait_server(port, timeout_s=240.0):
            print("ERROR: FLM NPU server failed to start in time.", file=sys.stderr)
            proc.terminate()
            proc.wait(timeout=5)
            log_fp.seek(0)
            print(log_fp.read(), file=sys.stderr)
            return 1

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if think is not None:
            payload["think"] = bool(think)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read().decode("utf-8"))
        dt = time.perf_counter() - t0

        msg = resp["choices"][0]["message"]
        if msg.get("reasoning_content"):
            print("<think>")
            print(msg["reasoning_content"])
            print("</think>\n")
        print(msg.get("content", ""))
        usage = resp.get("usage", {})
        ctok = usage.get("completion_tokens", 0)
        ptok = usage.get("prompt_tokens", 0)
        print(f"\n[NPU RAM] prompt={ptok} tok | gen={ctok} tok | wall={dt:.2f}s ({ctok / max(dt, 1e-6):.2f} tok/s)")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fp.close()


def cmd_serve(args: argparse.Namespace) -> int:
    cmd = [
        str(FLM_EXE), "serve", args.model,
        "--port", str(args.port),
        "--ctx-len", str(args.ctx_len),
        "--pmode", args.pmode,
    ]
    if args.host:
        cmd += ["--host", args.host]
    print(f"Starting Bonsai NPU2 OpenAI server for {args.model} on port {args.port} (RAM-only, 0 GPU VRAM)...")
    return subprocess.run(cmd, env=flm_env()).returncode


def cmd_bench(args: argparse.Namespace) -> int:
    cmd = [
        str(FLM_EXE), "bench", args.model,
        "--ctx-len", str(args.ctx_len),
        "--pmode", args.pmode,
        "--bench-iterations", str(args.iterations),
    ]
    return subprocess.run(cmd, env=flm_env()).returncode


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bonsai-npu",
        description="AMD Ryzen AI XDNA2 NPU runner (RAM-resident) for PrismML Bonsai 2 & 2.5 series",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List local Bonsai GGUFs and converted NPU2 models")
    p_list.set_defaults(func=cmd_list)

    p_val = sub.add_parser("validate", help="Validate AMD XDNA2 NPU hardware & driver")
    p_val.set_defaults(func=cmd_validate)

    p_conv = sub.add_parser("convert", help="Convert Bonsai GGUF(s) into AMD NPU2 Q4NX packages")
    p_conv.add_argument("models", nargs="*", help="Model tag(s) (e.g. bonsai-2.5:27b-mtp) or .gguf path(s)")
    p_conv.add_argument("--all", action="store_true", help="Convert all discovered local Bonsai GGUFs")
    p_conv.add_argument("--series", choices=["bonsai-2", "bonsai-2.5", "bonsai-1"], help="Convert one series")
    p_conv.add_argument("--tag", help="Override target model tag (e.g. bonsai-2.5:custom)")
    p_conv.add_argument("--storage-dir", help="Optional alternate drive/folder for large model weights (linked via NTFS junction)")
    p_conv.set_defaults(func=cmd_convert)

    p_run = sub.add_parser("run", help="Run interactive chat or single prompt on AMD NPU")
    p_run.add_argument("model", help="Model tag (e.g. bonsai-2:2b, bonsai-2.5:27b-mtp)")
    p_run.add_argument("-p", "--prompt", help="Single prompt to run non-interactively")
    p_run.add_argument("--ctx-len", type=int, default=4096)
    p_run.add_argument("--max-tokens", type=int, default=256)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--think", type=int, choices=[0, 1], default=None)
    p_run.add_argument("--pmode", default="performance", choices=["default", "powersaver", "balanced", "performance", "turbo"])
    p_run.set_defaults(func=cmd_run)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP server on AMD NPU")
    p_srv.add_argument("model", help="Model tag (e.g. bonsai-2.5:27b-mtp)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=52625)
    p_srv.add_argument("--ctx-len", type=int, default=8192)
    p_srv.add_argument("--think", type=int, choices=[0, 1], default=None)
    p_srv.add_argument("--pmode", default="performance", choices=["default", "powersaver", "balanced", "performance", "turbo"])
    p_srv.set_defaults(func=cmd_serve)

    p_bench = sub.add_parser("bench", help="Benchmark NPU prefill/decode throughput")
    p_bench.add_argument("model", help="Model tag")
    p_bench.add_argument("--ctx-len", type=int, default=4096)
    p_bench.add_argument("--iterations", type=int, default=2)
    p_bench.add_argument("--pmode", default="performance")
    p_bench.set_defaults(func=cmd_bench)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
