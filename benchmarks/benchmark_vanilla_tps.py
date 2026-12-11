#!/usr/bin/env python3
"""Vanilla Inference Rollout TPS Benchmark across AMD Ryzen AI XDNA2 NPU Models.

Measures prefill tok/s, decode tok/s, TTFT, host CPU cores used, process RSS RAM,
and discrete GPU VRAM delta across all locally available models in Dexy's NPU Runners:
  - Bonsai 2 series (2B, 4B, 9B) via FastFlowLM fused XDNA2 xclbins
  - Dory 1.0-4B (loops=1, loops=2) via non-mechinterp fast NPU+RAM mode
  - Nanbeige 4.2-3B (loops=1, loops=2) via non-mechinterp fast NPU+RAM mode
  - Inkling-2-Mini (gguf-fast, passes=1 & passes=3) via non-mechinterp fast NPU+RAM mode
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil


PROMPT = "Write a short paragraph explaining how a bicycle stays upright while moving."


def gpu_vram_mib() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def bench_flm_model(
    model_tag: str,
    flm_dir: Path,
    bonsai_root: Path,
    max_tokens: int = 64,
    port: int = 52645,
    pmode: str = "turbo",
) -> Dict[str, Any]:
    """Benchmark a fused FLM XDNA2 NPU model (Bonsai 2B/4B/9B) via streaming SSE for exact TTFT & decode TPS."""
    flm_exe = flm_dir / "flm.exe"
    env = os.environ.copy()
    env["FLM_MODEL_PATH"] = str(bonsai_root)
    env["FLM_XCLBIN_PATH"] = str(flm_dir)
    ml = bonsai_root / "runtime" / "model_list.json"
    if ml.exists():
        env["FLM_CONFIG_PATH"] = str(ml)
    env["FLM_Q38_VISION"] = "0"

    cmd = [str(flm_exe), "serve", model_tag, "--port", str(port), "--ctx-len", "2048", "--pmode", pmode]
    t_load0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ps = psutil.Process(proc.pid)
    try:
        # Wait for server ready
        ready = False
        while time.perf_counter() - t_load0 < 180.0:
            if proc.poll() is not None:
                raise RuntimeError(f"flm serve {model_tag} exited early with rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.3)
        if not ready:
            raise TimeoutError(f"flm serve {model_tag} timed out starting")
        load_s = time.perf_counter() - t_load0

        # Warmup short call (1 token) so xclbin/DMA is hot
        warm_payload = json.dumps({
            "model": model_tag,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 2,
            "temperature": 0.0,
            "think": False,
            "stream": False,
        }).encode("utf-8")
        req_w = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=warm_payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_w, timeout=120) as rw:
            rw.read()

        # Timed streaming vanilla rollout
        payload = json.dumps({
            "model": model_tag,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "think": False,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )

        vram0 = gpu_vram_mib()
        cpu0 = ps.cpu_times()
        t0 = time.perf_counter()
        t_first: Optional[float] = None
        chunks: List[str] = []
        usage: Dict[str, Any] = {}
        n_text_chunks = 0

        with urllib.request.urlopen(req, timeout=300) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                obj = json.loads(data_s)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    txt = delta.get("content") or delta.get("reasoning_content") or ""
                    if txt:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks.append(txt)
                        n_text_chunks += 1

        t_end = time.perf_counter()
        cpu1 = ps.cpu_times()
        rss_gb = ps.memory_info().rss / (1024**3)
        vram1 = gpu_vram_mib()

        wall_s = t_end - t0
        ttft_s = (t_first - t0) if t_first is not None else wall_s
        dec_s = max(t_end - (t_first or t0), 1e-6)
        ptok = int(usage.get("prompt_tokens") or 20)
        ctok = int(usage.get("completion_tokens") or max(n_text_chunks, 1))
        cpu_cores = ((cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)) / max(wall_s, 1e-6)

        # Pure decode tok/s = (ctok - 1) / (t_end - t_first) when ctok > 1
        dec_tps = (ctok - 1) / dec_s if ctok > 1 else ctok / wall_s
        pf_tps = ptok / max(ttft_s, 1e-6)
        sample = "".join(chunks).strip().replace("\n", " ")[:140]

        res = {
            "model": model_tag,
            "family": "bonsai-2",
            "backend": f"FLM fused xclbin (pure NPU+RAM, pmode={pmode})",
            "load_s": round(load_s, 2),
            "prompt_tokens": ptok,
            "gen_tokens": ctok,
            "ttft_s": round(ttft_s, 3),
            "prefill_tps": round(pf_tps, 2),
            "decode_tps": round(dec_tps, 2),
            "e2e_tps": round(ctok / max(wall_s, 1e-6), 2),
            "cpu_cores": round(cpu_cores, 2),
            "rss_gb": round(rss_gb, 2),
            "gpu_vram_delta_mib": (vram1 - vram0) if (vram0 is not None and vram1 is not None) else None,
            "sample": sample,
        }
        print(
            f"[OK] {model_tag:20s} | prefill={res['prefill_tps']:6.1f} tok/s (TTFT {res['ttft_s']:.2f}s) | "
            f"decode={res['decode_tps']:6.2f} tok/s ({ctok} tok) | CPU={res['cpu_cores']:.2f} cores | RSS={res['rss_gb']:.2f} GB",
            flush=True,
        )
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()


def bench_deli_fast_subprocess(
    model_key: str,
    model_dir: Path,
    loops: int,
    gen_tokens: int,
    engine_dir: Path,
    flm_dir: Path,
    bridge_dll: Path,
) -> Dict[str, Any]:
    """Run Dory or Nanbeige in an isolated subprocess in non-mechinterp fast mode (1 passive CPU thread)."""
    code = r"""
import json, os, sys, time, torch, psutil
from pathlib import Path
from transformers import AutoTokenizer
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host
from npu_deli.dory_runner import DoryNPURunner
from npu_deli.nanbeige_runner import NanbeigeNPURunner

configure_low_cpu_host(1)
model_key = sys.argv[1]
model_dir = Path(sys.argv[2])
loops = int(sys.argv[3])
gen_tokens = int(sys.argv[4])
prompt = sys.argv[5]

proc = psutil.Process()
t_l0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(str(model_dir))
b = Xdna2DeliBackend(lm_head_xclbin=None)
if model_key == "dory":
    r = DoryNPURunner(model_dir, backend=b, use_npu=True, fast_mode=True)
else:
    r = NanbeigeNPURunner(model_dir, backend=b, use_npu=True, fast_mode=True)
load_s = time.perf_counter() - t_l0

# Build chat prompt
msgs = [{"role": "user", "content": prompt}]
try:
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
prompt_ids = tok.encode(text, add_special_tokens=False)

# Warmup 2-token prefill
kv_w = {}
w_ids = torch.tensor([prompt_ids[:2]], dtype=torch.long)
if model_key == "dory":
    _ = r.forward(w_ids, n_loops=loops, kv_cache=kv_w, pos_offset=0, kv_mode="last_loop")
else:
    _ = r.forward(w_ids, n_loops=loops, kv_cache=kv_w, pos_offset=0)

# Batched 256-token prefill throughput (saturated NPU M=256 tile)
kv_b = {}
batch_ids = torch.tensor([(prompt_ids * ((256 // len(prompt_ids)) + 1))[:256]], dtype=torch.long)
t_b0 = time.perf_counter()
if model_key == "dory":
    _ = r.forward(batch_ids, n_loops=loops, kv_cache=kv_b, pos_offset=0, kv_mode="last_loop")
else:
    _ = r.forward(batch_ids, n_loops=loops, kv_cache=kv_b, pos_offset=0)
t_b256 = time.perf_counter() - t_b0

# Timed vanilla rollout
kv = {}
ids_t = torch.tensor([prompt_ids], dtype=torch.long)
st0 = b.stats()
c0 = proc.cpu_times()
t0 = time.perf_counter()
if model_key == "dory":
    logits = r.forward(ids_t, n_loops=loops, kv_cache=kv, pos_offset=0, kv_mode="last_loop")
else:
    logits = r.forward(ids_t, n_loops=loops, kv_cache=kv, pos_offset=0)
t_pf = time.perf_counter() - t0

gen_ids = []
next_tok = int(logits[0, -1].argmax().item())
gen_ids.append(next_tok)
pos = len(prompt_ids)
t_d0 = time.perf_counter()
for _ in range(gen_tokens - 1):
    tok_t = torch.tensor([[next_tok]], dtype=torch.long)
    if model_key == "dory":
        lg = r.forward(tok_t, n_loops=loops, kv_cache=kv, pos_offset=pos, kv_mode="last_loop")
    else:
        lg = r.forward(tok_t, n_loops=loops, kv_cache=kv, pos_offset=pos)
    next_tok = int(lg[0, -1].argmax().item())
    gen_ids.append(next_tok)
    pos += 1
t_dec = time.perf_counter() - t_d0
c1 = proc.cpu_times()
st1 = b.stats()

wall_s = t_pf + t_dec
cpu_cores = ((c1.user - c0.user) + (c1.system - c0.system)) / max(wall_s, 1e-6)
rss_gb = proc.memory_info().rss / (1024**3)
sample = tok.decode(gen_ids, skip_special_tokens=True).strip().replace("\n", " ")[:140]

out = {
    "model": f"{model_key} (loops={loops})",
    "family": model_key,
    "backend": (
        "mm_rtm2_glu fused Q4_K+BFP16 + fused BOs + turbo (1 CPU thread)"
        if b.has_rtm2
        else "xdna2_deli_npu fast mode (dequant+mm, 1 CPU thread)"
    ),
    "load_s": round(load_s, 2),
    "prompt_tokens": len(prompt_ids),
    "gen_tokens": len(gen_ids),
    "ttft_s": round(t_pf, 3),
    "prefill_tps": round(len(prompt_ids) / max(t_pf, 1e-6), 2),
    "prefill_256_tps": round(256.0 / max(t_b256, 1e-6), 2),
    "decode_tps": round((len(gen_ids) - 1) / max(t_dec, 1e-6), 3),
    "e2e_tps": round(len(gen_ids) / max(wall_s, 1e-6), 3),
    "cpu_cores": round(cpu_cores, 2),
    "rss_gb": round(rss_gb, 2),
    "npu_dispatches": (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"]),
    "sample": sample,
}
print("BENCH_JSON:" + json.dumps(out))
r.close(); b.close()
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(engine_dir)
    env["NPU_DELI_FLM_DIR"] = str(flm_dir)
    env["NPU_DELI_BRIDGE_DLL"] = str(bridge_dll)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["NPU_DELI_SKIP_PMODE"] = "1"

    time.sleep(1.5)
    vram0 = gpu_vram_mib()
    p = subprocess.run(
        [sys.executable, "-c", code, model_key, str(model_dir), str(loops), str(gen_tokens), PROMPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    vram1 = gpu_vram_mib()
    if p.returncode != 0:
        raise RuntimeError(f"{model_key} loops={loops} failed: {p.stderr[-500:]}")
    for line in p.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            res = json.loads(line[len("BENCH_JSON:"):])
            res["gpu_vram_delta_mib"] = (vram1 - vram0) if (vram0 is not None and vram1 is not None) else None
            print(
                f"[OK] {res['model']:20s} | prefill(256t)={res['prefill_256_tps']:5.1f} tok/s (prompt TTFT {res['ttft_s']:.2f}s) | "
                f"decode={res['decode_tps']:6.3f} tok/s ({res['gen_tokens']} tok) | CPU={res['cpu_cores']:.2f} cores | RSS={res['rss_gb']:.2f} GB",
                flush=True,
            )
            return res
    raise RuntimeError(f"Missing BENCH_JSON for {model_key}: {p.stdout[-300:]}")


def bench_inkling_fast_subprocess(
    gguf_path: Path,
    passes: int,
    gen_tokens: int,
    repo_root: Path,
    flm_dir: Path,
    bridge_dll: Path,
    llama_url: str = "http://127.0.0.1:18241",
) -> Dict[str, Any]:
    """Benchmark Inkling-2-Mini (gguf-fast non-mechinterp mode, 1 passive CPU thread) on warm NPU rollout."""
    code = r"""
import json, os, sys, time, torch, psutil
from pathlib import Path
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host
from inkling2_runner import Inkling2NPURunner, InklingCache

configure_low_cpu_host(1)
gguf_path = Path(sys.argv[1])
passes = int(sys.argv[2])
gen_tokens = int(sys.argv[3])
prompt = sys.argv[4]
llama_url = sys.argv[5]

# Tokenize via live llama-server if available, else fallback
prompt_ids = None
try:
    import requests
    tr = requests.post(f"{llama_url}/tokenize", json={"content": prompt, "add_special": False}, timeout=5)
    if tr.status_code == 200:
        prompt_ids = tr.json().get("tokens")
except Exception:
    pass
if not prompt_ids:
    prompt_ids = [371, 151451, 149879, 151194, 149884]

proc = psutil.Process()
t_l0 = time.perf_counter()
b = Xdna2DeliBackend(lm_head_xclbin=None)
r = Inkling2NPURunner(
    gguf_path,
    backend=b,
    use_npu=True,
    max_cached_experts=2048,
    load_vocab=True,
    fast_mode=True,
)
load_s = time.perf_counter() - t_l0

# Cold prefill (populates dense + active expert Q4_1 BOs on XDNA2 NPU)
ids_t = torch.tensor([prompt_ids], dtype=torch.long)
cache_cold = InklingCache()
t_c0 = time.perf_counter()
_ = r.forward(ids_t, n_passes=passes, cache=cache_cold, use_npu=True)
t_cold_pf = time.perf_counter() - t_c0

# Timed warm prefill + autoregressive decode rollout (experts resident in XDNA2 BOs)
cache = InklingCache()
st0 = b.stats()
c0 = proc.cpu_times()
t0 = time.perf_counter()
logits = r.forward(ids_t, n_passes=passes, cache=cache, use_npu=True)
t_pf = time.perf_counter() - t0

gen_ids = []
next_tok = int(logits[0, -1].argmax().item())
gen_ids.append(next_tok)
pos = len(prompt_ids)
t_d0 = time.perf_counter()
for _ in range(gen_tokens - 1):
    tok_t = torch.tensor([[next_tok]], dtype=torch.long)
    lg = r.forward(tok_t, n_passes=passes, pos_offset=pos, cache=cache, use_npu=True)
    next_tok = int(lg[0, -1].argmax().item())
    gen_ids.append(next_tok)
    pos += 1
t_dec = time.perf_counter() - t_d0
c1 = proc.cpu_times()
st1 = b.stats()

wall_s = t_pf + t_dec
cpu_cores = ((c1.user - c0.user) + (c1.system - c0.system)) / max(wall_s, 1e-6)
rss_gb = proc.memory_info().rss / (1024**3)
vocab = r.store.gguf.vocab_tokens or []
sample = "".join(vocab[i].replace("Ġ", " ").replace("Ċ", "\n") if i < len(vocab) else "" for i in gen_ids).strip()[:140]

out = {
    "model": f"inkling-2-mini (p={passes})",
    "family": "inkling-2-mini",
    "backend": (
        "gguf-fast (mm_rtm2_glu + C++ GGML->Q4_K + fused dense/8-exp BOs + turbo)"
        if b.has_rtm2
        else "gguf-fast (dequant+mm + LRU expert BOs, 1 CPU thread)"
    ),
    "load_s": round(load_s, 2),
    "cold_prefill_s": round(t_cold_pf, 2),
    "prompt_tokens": len(prompt_ids),
    "gen_tokens": len(gen_ids),
    "ttft_s": round(t_pf, 3),
    "prefill_tps": round(len(prompt_ids) / max(t_pf, 1e-6), 2),
    "decode_tps": round((len(gen_ids) - 1) / max(t_dec, 1e-6), 3),
    "e2e_tps": round(len(gen_ids) / max(wall_s, 1e-6), 3),
    "cpu_cores": round(cpu_cores, 2),
    "rss_gb": round(rss_gb, 2),
    "npu_dispatches": (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"]),
    "expert_cache": r.store.cache_stats(),
    "sample": sample,
}
print("BENCH_JSON:" + json.dumps(out))
r.close(); b.close()
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo_root / 'shared' / 'xdna2-deli-engine'};{repo_root / 'models' / 'inkling-2-mini'}"
    env["NPU_DELI_FLM_DIR"] = str(flm_dir)
    env["NPU_DELI_BRIDGE_DLL"] = str(bridge_dll)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["NPU_DELI_SKIP_PMODE"] = "1"

    time.sleep(1.5)
    vram0 = gpu_vram_mib()
    p = subprocess.run(
        [sys.executable, "-c", code, str(gguf_path), str(passes), str(gen_tokens), PROMPT, llama_url],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    vram1 = gpu_vram_mib()
    if p.returncode != 0:
        raise RuntimeError(f"inkling-2-mini passes={passes} failed: {p.stderr[-500:]}")
    for line in p.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            res = json.loads(line[len("BENCH_JSON:"):])
            res["gpu_vram_delta_mib"] = (vram1 - vram0) if (vram0 is not None and vram1 is not None) else None
            print(
                f"[OK] {res['model']:20s} | warm_prefill={res['prefill_tps']:5.2f} tok/s (TTFT {res['ttft_s']:.2f}s) | "
                f"decode={res['decode_tps']:6.3f} tok/s ({res['gen_tokens']} tok) | CPU={res['cpu_cores']:.2f} cores | RSS={res['rss_gb']:.2f} GB",
                flush=True,
            )
            return res
    raise RuntimeError(f"Missing BENCH_JSON for inkling: {p.stdout[-300:]}")


def bench_basil_fast_subprocess(
    model_dir: Path,
    mode: str,
    loops: int,
    gen_tokens: int,
    engine_dir: Path,
    flm_dir: Path,
    bridge_dll: Path,
) -> Dict[str, Any]:
    """Run Basil-1B in an isolated subprocess in non-mechinterp fast mode (1 passive CPU thread)."""
    code = r"""
import json, sys, time, psutil
from pathlib import Path
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host
from npu_deli.basil_runner import BasilNPURunner

configure_low_cpu_host(1)
model_dir = Path(sys.argv[1])
mode = sys.argv[2]
loops = int(sys.argv[3])
gen_tokens = int(sys.argv[4])
prompt = sys.argv[5]

proc = psutil.Process()
t_l0 = time.perf_counter()
b = Xdna2DeliBackend(lm_head_xclbin=None)
r = BasilNPURunner(model_dir, backend=b, use_npu=True, fast_mode=True)
load_s = time.perf_counter() - t_l0

# Warmup 1 block
_ = r.generate(prompt, mode="stepwise", max_new_tokens=4, think=True, n_loops=loops, seed=42)

st0 = b.stats()
c0 = proc.cpu_times()
text, gs = r.generate(prompt, mode=mode, max_new_tokens=gen_tokens, think=True, n_loops=loops, seed=42)
c1 = proc.cpu_times()
st1 = b.stats()
cpu_cores = ((c1.user - c0.user) + (c1.system - c0.system)) / max(gs.elapsed_s, 1e-6)
rss_gb = proc.memory_info().rss / (1024**3)
out = {
    "model": f"basil-1b ({mode}, loops={loops})",
    "family": "basil-1b",
    "backend": (
        "mm_rtm2_glu fused Q4_K+BFP16 + shared-prefix block-diffusion + turbo (1 CPU thread)"
        if b.has_rtm2
        else "xdna2_deli_npu fast mode (dequant+mm, 1 CPU thread)"
    ),
    "load_s": round(load_s, 2),
    "gen_tokens": gs.tokens,
    "forward_passes": gs.forward_passes,
    "tpf": round(gs.tpf, 2),
    "ttft_s": round(gs.prefill_s, 3),
    "decode_tps": round(gs.decode_tps, 2),
    "e2e_tps": round(gs.tps, 2),
    "cpu_cores": round(cpu_cores, 2),
    "rss_gb": round(rss_gb, 2),
    "npu_dispatches": (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"]),
    "sample": text.strip().replace("\n", " ")[:140],
}
print("BENCH_JSON:" + json.dumps(out))
r.close(); b.close()
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(engine_dir)
    env["NPU_DELI_FLM_DIR"] = str(flm_dir)
    env["NPU_DELI_BRIDGE_DLL"] = str(bridge_dll)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["NPU_DELI_SKIP_PMODE"] = "1"

    time.sleep(1.5)
    vram0 = gpu_vram_mib()
    p = subprocess.run(
        [sys.executable, "-c", code, str(model_dir), mode, str(loops), str(gen_tokens), PROMPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    vram1 = gpu_vram_mib()
    if p.returncode != 0:
        raise RuntimeError(f"basil-1b mode={mode} loops={loops} failed: {p.stderr[-500:]}")
    for line in p.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            res = json.loads(line[len("BENCH_JSON:"):])
            res["gpu_vram_delta_mib"] = (vram1 - vram0) if (vram0 is not None and vram1 is not None) else None
            print(
                f"[OK] {res['model']:28s} | decode={res['decode_tps']:6.2f} tok/s (TPF={res['tpf']:.2f}, {res['gen_tokens']} tok) | "
                f"CPU={res['cpu_cores']:.2f} cores | RSS={res['rss_gb']:.2f} GB",
                flush=True,
            )
            return res
    raise RuntimeError(f"Missing BENCH_JSON for basil: {p.stdout[-300:]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark vanilla inference rollout TPS across AMD XDNA2 NPU models")
    ap.add_argument("--flm-dir", type=Path, required=True)
    ap.add_argument("--bonsai-root", type=Path, required=True)
    ap.add_argument("--models-root", type=Path, required=True, help="Root containing dory-1.0-4b-npu & nanbeige-4.2-3b-npu")
    ap.add_argument("--inkling-gguf", type=Path, default=None)
    ap.add_argument("--pmode", default="turbo", help="XDNA2 NPU power mode for FLM models (default: turbo)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "vanilla_npu_tps.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    engine_dir = repo_root / "shared" / "xdna2-deli-engine"
    bridge_dll = engine_dir / "native" / "build" / "xdna2_deli_npu.dll"

    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []

    print(f"=== Vanilla Inference Rollout NPU Benchmark (pmode={args.pmode}) ===\nPrompt: {PROMPT!r}\n", flush=True)

    # 1. Configure XDNA2 NPU power mode ONCE before launching model subprocesses
    import shutil
    xrt_smi = shutil.which("xrt-smi") or r"C:\Windows\System32\AMD\xrt-smi.exe"
    if args.pmode and os.path.exists(xrt_smi):
        subprocess.run([xrt_smi, "configure", "--pmode", args.pmode], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        time.sleep(0.5)

    # 2. Bonsai 2 series (fused FLM XDNA2 xclbins)
    for tag, folder in [
        ("bonsai-2:2b", "bonsai-2-2b-NPU2"),
        ("bonsai-2:4b", "bonsai-2-4b-NPU2"),
        ("bonsai-2:9b", "bonsai-2-9b-NPU2"),
    ]:
        if (args.bonsai_root / "models" / folder / "model.q4nx").exists():
            try:
                results.append(bench_flm_model(tag, args.flm_dir, args.bonsai_root, max_tokens=64, pmode=args.pmode))
            except Exception as e:
                print(f"[FAIL] {tag}: {e}", flush=True)
                skipped.append({"model": tag, "reason": str(e)})
        else:
            skipped.append({"model": tag, "reason": "not converted locally"})

    # Check RAM before 27B (needs ~24 GB RSS live; try/except so transient OOM never aborts suite)
    free_gb = psutil.virtual_memory().available / (1024**3)
    if (args.bonsai_root / "models" / "bonsai-2.5-27b-mtp-NPU2" / "model.q4nx").exists():
        if free_gb >= 24.5:
            try:
                results.append(bench_flm_model("bonsai-2.5:27b-mtp", args.flm_dir, args.bonsai_root, max_tokens=32, pmode=args.pmode))
            except Exception as e:
                print(f"[FAIL] bonsai-2.5:27b-mtp: {e}", flush=True)
                skipped.append({"model": "bonsai-2.5:27b-mtp", "reason": str(e)})
        else:
            msg = f"Skipped live load (24 GB RSS peak needs >=24.5 GB free RAM; only {free_gb:.2f} GB free)"
            print(f"[SKIP] bonsai-2.5:27b-mtp: {msg}", flush=True)
            skipped.append({"model": "bonsai-2.5:27b-mtp", "reason": msg})

    def _save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "hardware": "AMD Ryzen AI XDNA2 (Strix Point, aie2p, 32 cores)",
                    "pmode": args.pmode,
                    "prompt": PROMPT,
                    "results": results,
                    "skipped": skipped,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    _save()

    # 3. Dory 1.0-4B (non-mechinterp fast mode: loops=1 & loops=2, 32-token rollout)
    dory_dir = args.models_root / "dory-1.0-4b-npu"
    if dory_dir.exists():
        for lp in (1, 2):
            try:
                results.append(bench_deli_fast_subprocess("dory", dory_dir, lp, 32, engine_dir, args.flm_dir, bridge_dll))
            except Exception as e:
                print(f"[FAIL] dory loops={lp}: {e}", flush=True)
                skipped.append({"model": f"dory (loops={lp})", "reason": str(e)})
            _save()

    # 4. Nanbeige 4.2-3B (non-mechinterp fast mode: loops=1 & loops=2, 32-token rollout)
    nb_dir = args.models_root / "nanbeige-4.2-3b-npu"
    if nb_dir.exists():
        for lp in (1, 2):
            try:
                results.append(bench_deli_fast_subprocess("nanbeige", nb_dir, lp, 32, engine_dir, args.flm_dir, bridge_dll))
            except Exception as e:
                print(f"[FAIL] nanbeige loops={lp}: {e}", flush=True)
                skipped.append({"model": f"nanbeige (loops={lp})", "reason": str(e)})
            _save()

    # 5. Basil-1B (non-mechinterp fast mode: lossless & gated_of, 64-token rollout)
    basil_dir = args.models_root / "basil-1b-npu"
    if basil_dir.exists():
        for bmode in ("lossless", "gated_of"):
            try:
                results.append(bench_basil_fast_subprocess(basil_dir, bmode, 4, 64, engine_dir, args.flm_dir, bridge_dll))
            except Exception as e:
                print(f"[FAIL] basil-1b {bmode}: {e}", flush=True)
                skipped.append({"model": f"basil-1b ({bmode})", "reason": str(e)})
            _save()

    # 6. Inkling-2-Mini (gguf-fast non-mechinterp mode: passes=1 & passes=3)
    if args.inkling_gguf and args.inkling_gguf.exists():
        for p in (1, 3):
            try:
                results.append(bench_inkling_fast_subprocess(args.inkling_gguf, p, 8, repo_root, args.flm_dir, bridge_dll))
            except Exception as e:
                print(f"[FAIL] inkling-2-mini p={p}: {e}", flush=True)
                skipped.append({"model": f"inkling-2-mini (p={p})", "reason": str(e)})
            _save()

    _save()
    print(f"\nSaved full benchmark report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
