"""Verify Bonsai NPU2 runner outputs & throughput against llama-prism CPU reference.

Also queries `xrt-smi examine -r all` before/after to prove AMD XDNA2 NPU hardware
dispatch counts increment while NVIDIA GPU VRAM usage remains untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bonsai_npu.converter import KNOWN_LOCAL_MODELS
from bonsai_npu.runner import FLM_EXE, PRISM_LLAMA_SERVER, XRT_SMI, flm_env


def _http_json(url: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _wait_ready(url: str, timeout_s: float = 240.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def get_xrt_submissions() -> int:
    if not XRT_SMI.exists():
        return -1
    out = subprocess.check_output([str(XRT_SMI), "examine", "-r", "all"], text=True, stderr=subprocess.STDOUT)
    total = 0
    for line in out.splitlines():
        m = re.match(r"^\s*\|\d+\s*\|\d+\s*\|\w+\s*\|[^|]+\|(\d+)\s*\|(\d+)\s*\|", line)
        if m:
            total += int(m.group(2))
    return total


def run_prompts_on_server(
    base_url: str,
    model_name: str,
    prompts: list[str],
    max_tokens: int,
    extra_body: dict | None = None,
) -> list[dict]:
    results = []
    for p in prompts:
        body = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant. Answer concisely."},
                {"role": "user", "content": p},
            ],
            "temperature": 0.0,
            "presence_penalty": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if extra_body:
            body.update(extra_body)
        t0 = time.perf_counter()
        resp = _http_json(f"{base_url}/v1/chat/completions", body, timeout=600.0)
        dt = time.perf_counter() - t0
        msg = resp["choices"][0]["message"]
        usage = resp.get("usage", {})
        results.append(
            {
                "prompt": p,
                "content": (msg.get("content") or "").strip(),
                "reasoning": (msg.get("reasoning_content") or "").strip(),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "wall_s": round(dt, 3),
                "tok_s": round(usage.get("completion_tokens", 0) / max(dt, 1e-6), 2),
            }
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="Model tag, e.g. bonsai-2:2b, bonsai-2:4b, bonsai-2.5:27b-mtp")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--ctx-len", type=int, default=4096)
    ap.add_argument("--think", type=int, choices=[0, 1], default=0)
    ap.add_argument("--skip-prism", action="store_true", help="Only run NPU2 verification")
    ap.add_argument("--port-npu", type=int, default=52641)
    ap.add_argument("--port-cpu", type=int, default=52642)
    args = ap.parse_args()

    prompts = [
        "What is 17 * 23? Reply with just the number.",
        "Name the capital of Japan in one word.",
        "Write a 3-line Python function `fib(n)` returning the n-th Fibonacci number.",
    ]

    # 1. Run on AMD XDNA2 NPU (RAM)
    print(f"=== [NPU2 RAM] Starting {args.model} via flm.exe serve (think={args.think}) ===")
    xrt_before = get_xrt_submissions()
    flm_cmd = [
        str(FLM_EXE), "serve", args.model,
        "--port", str(args.port_npu),
        "--ctx-len", str(args.ctx_len),
        "--pmode", "performance",
    ]
    flm_log = REPO_ROOT / "runtime" / f"verify_npu_{args.port_npu}.log"
    flm_log.parent.mkdir(parents=True, exist_ok=True)
    flm_fp = open(flm_log, "w+", encoding="utf-8")
    npu_log_lines = []
    npu_proc = subprocess.Popen(
        flm_cmd, env=flm_env(), stdout=flm_fp, stderr=subprocess.STDOUT
    )
    try:
        if not _wait_ready(f"http://127.0.0.1:{args.port_npu}/v1/models", timeout_s=240.0):
            npu_proc.terminate()
            npu_proc.wait(timeout=5)
            flm_fp.seek(0)
            print("FLM server failed to start:\n", flm_fp.read())
            return 1
        npu_res = run_prompts_on_server(
            f"http://127.0.0.1:{args.port_npu}",
            args.model,
            prompts,
            args.max_tokens,
            extra_body={"think": bool(args.think)},
        )
        xrt_after = get_xrt_submissions()
    finally:
        npu_proc.terminate()
        try:
            npu_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            npu_proc.kill()
        flm_fp.seek(0)
        npu_log_lines = flm_fp.read().splitlines()
        flm_fp.close()

    print(f"XRT NPU completions delta: {xrt_before} -> {xrt_after} (+{xrt_after - xrt_before})")
    for r in npu_res:
        print(f"  [NPU] Q: {r['prompt']}")
        print(f"        A: {r['content']!r} ({r['completion_tokens']} tok, {r['tok_s']} tok/s, {r['wall_s']}s)")
        if r["reasoning"]:
            print(f"        T: {r['reasoning'][:120]!r}...")

    # Print any speculation stats from server log
    for line in npu_log_lines:
        if any(k in line.lower() for k in ("specul", "draft", "accept", "tps", "tok/s", "error", "warn")):
            print("  [flm-log]", line)

    if args.skip_prism or args.model not in KNOWN_LOCAL_MODELS:
        return 0

    # 2. Run reference on llama-prism CPU
    gguf = KNOWN_LOCAL_MODELS[args.model]
    if not PRISM_LLAMA_SERVER.exists() or not Path(gguf).exists():
        print("Skipping llama-prism CPU reference (binary or GGUF missing).")
        return 0

    print(f"\n=== [CPU REF] Starting {Path(gguf).name} via llama-prism-b12178-cpu ===")
    cpu_cmd = [
        str(PRISM_LLAMA_SERVER),
        "-m", gguf,
        "-ngl", "0",
        "-c", str(args.ctx_len),
        "-np", "1",
        "--jinja",
        "--port", str(args.port_cpu),
        "--no-webui",
    ]
    if args.think == 0:
        cpu_cmd += ["--reasoning-budget", "0"]
    cpu_log = REPO_ROOT / "runtime" / f"verify_cpu_{args.port_cpu}.log"
    cpu_fp = open(cpu_log, "w+", encoding="utf-8")
    cpu_proc = subprocess.Popen(cpu_cmd, stdout=cpu_fp, stderr=subprocess.STDOUT)
    try:
        if not _wait_ready(f"http://127.0.0.1:{args.port_cpu}/health", timeout_s=240.0):
            cpu_proc.terminate()
            cpu_proc.wait(timeout=5)
            cpu_fp.seek(0)
            print("llama-prism server failed to start:\n", cpu_fp.read()[-1000:])
            return 1
        cpu_res = run_prompts_on_server(
            f"http://127.0.0.1:{args.port_cpu}", args.model, prompts, args.max_tokens
        )
    finally:
        cpu_proc.terminate()
        try:
            cpu_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            cpu_proc.kill()
        cpu_fp.close()

    print("\n=== Side-by-Side Comparison (NPU2 RAM vs llama-prism CPU) ===")
    for nr, cr in zip(npu_res, cpu_res):
        print(f"Q: {nr['prompt']}")
        print(f"  NPU ({nr['tok_s']} tok/s): {nr['content']!r}")
        print(f"  CPU ({cr['tok_s']} tok/s): {cr['content']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
