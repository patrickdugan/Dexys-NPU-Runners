"""High-speed 16-way pipelined HTTP-Range streaming HF safetensors -> Compact Q4_1 AMD XDNA2 NPU converter.

Saturates 16 concurrent HTTP Range workers across both large tensors (4 MB sub-chunks) and
small tensors (bounded 16-tensor prefetch queue), writing ONLY compact Q4_1/Q8_0/FP32 files
to disk (~2.6 GB per model, zero 8 GB BF16 intermediate files).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import struct
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import torch

from npu_deli.q4_1 import pack_q4_1_nx, reorder_q4_1_for_dequant

DEFAULT_MODELS_ROOT = Path(os.environ.get("NPU_DELI_MODELS_DIR", str(Path.home() / "npu-models")))

MODEL_SPECS = {
    "dory": {
        "repo_id": "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
        "dir_name": "dory-1.0-4b-npu",
        "arch": "dory",
        "meta_files": [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        ],
    },
    "nanbeige": {
        "repo_id": "Nanbeige/Nanbeige4.2-3B",
        "dir_name": "nanbeige-4.2-3b-npu",
        "arch": "nanbeige",
        "meta_files": [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "tokenizer.model",
        ],
    },
}


def _load_optional_hf_token() -> Optional[str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    p = Path(os.environ["HF_TOKEN_FILE"]) if os.environ.get("HF_TOKEN_FILE") else None
    if p is not None and p.exists():
        try:
            t = p.read_text(encoding="utf-8").strip().splitlines()[0].strip()
            if t:
                return t
        except Exception:
            pass
    return None


def _make_session(hf_token: Optional[str]) -> requests.Session:
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "npu-deli-runner/1.0"})
    if hf_token:
        s.headers.update({"Authorization": f"Bearer {hf_token}"})
    return s


def _resolve_cdn_url(session: requests.Session, url: str) -> str:
    r = session.head(url, allow_redirects=True, timeout=30)
    r.raise_for_status()
    return r.url


def _http_get_chunk(url: str, byte_range: Tuple[int, int] | None = None, headers_extra: Optional[dict] = None, retries: int = 8) -> bytes:
    headers = {"User-Agent": "npu-deli-runner/1.0"}
    if headers_extra:
        headers.update(headers_extra)
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            r.raise_for_status()
            return r.content
        except Exception as e:
            last_err = e
            time.sleep(min(1.0 * (attempt + 1), 6.0))
    raise RuntimeError(f"Failed to fetch range={byte_range}: {last_err}")


def _fetch_safetensors_header(cdn_url: str) -> Tuple[int, dict]:
    raw8 = _http_get_chunk(cdn_url, (0, 7))
    hdr_len = struct.unpack("<Q", raw8)[0]
    hdr_bytes = _http_get_chunk(cdn_url, (8, 8 + hdr_len - 1))
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    return 8 + hdr_len, hdr


def _decode_tensor(raw: bytes, shape: List[int], dtype_str: str) -> torch.Tensor:
    if dtype_str == "BF16":
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
    if dtype_str == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).copy()
        return torch.from_numpy(arr).to(torch.float32).reshape(shape)
    if dtype_str == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
        return torch.from_numpy(arr).reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")


def _pack_embed_q8_0(w: torch.Tensor, group_size: int = 32) -> Tuple[np.ndarray, np.ndarray, float]:
    vocab, hidden = w.shape
    assert hidden % group_size == 0
    n_groups = hidden // group_size
    q_out = np.empty((vocab, hidden), dtype=np.int8)
    s_out = np.empty((vocab, n_groups), dtype=np.float16)
    sq_err = 0.0
    sq_ref = 0.0
    chunk = 8192
    for r0 in range(0, vocab, chunk):
        r1 = min(r0 + chunk, vocab)
        wf = w[r0:r1].to(torch.float32).reshape(r1 - r0, n_groups, group_size)
        amax = wf.abs().amax(dim=-1)
        scale = (amax / 127.0).clamp(min=1e-12).to(torch.float16).to(torch.float32)
        q = torch.clamp(torch.round(wf / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
        w_hat = q.to(torch.float32) * scale.unsqueeze(-1)
        diff = wf - w_hat
        sq_err += float((diff * diff).sum().item())
        sq_ref += float((wf * wf).sum().item())
        q_out[r0:r1] = q.reshape(r1 - r0, hidden).numpy()
        s_out[r0:r1] = scale.to(torch.float16).numpy()
    rel_l2 = (sq_err ** 0.5) / max(sq_ref ** 0.5, 1e-12)
    return q_out, s_out, rel_l2


def _canonical_dory_name(name: str) -> str:
    if name == "backbone.embeddings.weight":
        return "model.embed_tokens.weight"
    if name.startswith("backbone.layers."):
        parts = name.split(".")
        raw_idx = int(parts[2])
        layer_idx = raw_idx // 2
        tail = ".".join(parts[3:])
        if raw_idx % 2 == 0:
            if tail == "attn_alpha":
                return f"model.layers.{layer_idx}.lambda_1"
            if tail == "mixer.g_proj.weight":
                return f"model.layers.{layer_idx}.self_attn.gate_proj.weight"
            if tail.startswith("mixer."):
                return f"model.layers.{layer_idx}.self_attn.{tail[len('mixer.'):]}"
        else:
            if tail == "mlp_alpha":
                return f"model.layers.{layer_idx}.lambda_2"
            if tail.startswith("mixer."):
                return f"model.layers.{layer_idx}.mlp.{tail[len('mixer.'):]}"
    return name


def _submit_tensor_chunks(
    pool: concurrent.futures.ThreadPoolExecutor,
    url: str,
    b0: int,
    b1: int,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> List[concurrent.futures.Future]:
    futs = []
    pos = b0
    while pos <= b1:
        end = min(pos + chunk_bytes - 1, b1)
        futs.append(pool.submit(_http_get_chunk, url, (pos, end)))
        pos = end + 1
    return futs


def _gather_chunks(futs: List[concurrent.futures.Future], expected_bytes: int) -> bytes:
    if len(futs) == 1:
        return futs[0].result()
    out = bytearray(expected_bytes)
    off = 0
    for f in futs:
        part = f.result()
        out[off : off + len(part)] = part
        off += len(part)
    return bytes(out)


def convert_model(model_key: str, out_dir: Path | None = None, force: bool = False) -> Path:
    spec = MODEL_SPECS[model_key]
    repo_id = spec["repo_id"]
    arch = spec["arch"]
    out_dir = Path(out_dir) if out_dir else (DEFAULT_MODELS_ROOT / spec["dir_name"])
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        print(f"[{model_key}] Already converted at {out_dir} (use --force to reconvert)", flush=True)
        return out_dir

    hf_token = _load_optional_hf_token()
    session = _make_session(hf_token)
    auth_hdr = {"Authorization": f"Bearer {hf_token}"} if hf_token else None
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"

    print(f"[{model_key}] Downloading metadata & tokenizer files from {repo_id} (auth={'yes' if hf_token else 'anon'})...", flush=True)
    for fn in spec["meta_files"]:
        dst = out_dir / fn
        if dst.exists() and dst.stat().st_size > 0 and not force:
            continue
        try:
            data = _http_get_chunk(f"{base_url}/{fn}", headers_extra=auth_hdr)
            dst.write_bytes(data)
            print(f"  saved {fn} ({len(data)/1024:.1f} KB)", flush=True)
        except Exception as e:
            print(f"  optional {fn} skipped: {e}", flush=True)

    try:
        idx_raw = _http_get_chunk(f"{base_url}/model.safetensors.index.json", headers_extra=auth_hdr)
        idx_json = json.loads(idx_raw.decode("utf-8"))
        shard_files = sorted(set(idx_json["weight_map"].values()))
    except Exception:
        shard_files = ["model.safetensors"]

    print(f"[{model_key}] Resolving CDN URLs & headers for {len(shard_files)} shard(s)...", flush=True)
    tensor_entries: List[Tuple[str, str, str, int, int, int, List[int], str]] = []
    for sf in shard_files:
        cdn_url = _resolve_cdn_url(session, f"{base_url}/{sf}")
        data_base, hdr = _fetch_safetensors_header(cdn_url)
        for raw_name, meta in hdr.items():
            if raw_name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            canon = _canonical_dory_name(raw_name) if arch == "dory" else raw_name
            tensor_entries.append(
                (canon, raw_name, cdn_url, data_base + start, data_base + end - 1, end - start, meta["shape"], meta["dtype"])
            )

    tensor_entries.sort(key=lambda x: (x[2], x[3]))
    print(f"[{model_key}] Pipelined 16-worker Range streaming of {len(tensor_entries)} tensors...", flush=True)

    weights_bin_path = out_dir / "weights_q4_1.bin"
    embed_q_path = out_dir / "embed_q8_0.bin"
    embed_s_path = out_dir / "embed_q8_0_scales.bin"
    scalars_path = out_dir / "scalars.pt"

    q4_meta: Dict[str, dict] = {}
    scalars: Dict[str, torch.Tensor] = {}
    embed_meta: dict = {}

    t_start = time.perf_counter()
    bin_offset = 0
    total_streamed_bytes = 0
    rel_l2_list: List[float] = []

    # Bounded prefetch queue (max ~256 MB or 12 tensors in flight so RAM stays <1 GB and all 16 sockets stay busy!)
    max_inflight_bytes = 256 * 1024 * 1024
    max_inflight_count = 12

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool, open(weights_bin_path, "wb") as f_bin:
        queue: deque = deque()
        inflight_bytes = 0
        next_submit = 0

        def _refill() -> None:
            nonlocal next_submit, inflight_bytes
            while next_submit < len(tensor_entries) and len(queue) < max_inflight_count:
                entry = tensor_entries[next_submit]
                nb = entry[5]
                if len(queue) > 0 and inflight_bytes + nb > max_inflight_bytes:
                    break
                futs = _submit_tensor_chunks(pool, entry[2], entry[3], entry[4], chunk_bytes=8 * 1024 * 1024)
                queue.append((next_submit + 1, entry, futs))
                inflight_bytes += nb
                next_submit += 1

        _refill()
        while queue:
            idx, (canon, raw_name, url, b0, b1, nbytes, shape, dtype_str), futs = queue.popleft()
            raw = _gather_chunks(futs, nbytes)
            inflight_bytes -= nbytes
            _refill()

            total_streamed_bytes += len(raw)
            t = _decode_tensor(raw, shape, dtype_str)

            if canon == "model.embed_tokens.weight":
                q_arr, s_arr, rel = _pack_embed_q8_0(t, group_size=32)
                embed_q_path.write_bytes(q_arr.tobytes())
                embed_s_path.write_bytes(s_arr.tobytes())
                embed_meta = {
                    "shape": shape,
                    "group_size": 32,
                    "q_bytes": q_arr.nbytes,
                    "s_bytes": s_arr.nbytes,
                    "rel_l2": round(rel, 6),
                }
                elapsed = time.perf_counter() - t_start
                mb_s = (total_streamed_bytes / 1e6) / max(elapsed, 1e-6)
                print(
                    f"  [{idx:3d}/{len(tensor_entries)}] {canon} {shape} -> Q8_0 ({(q_arr.nbytes+s_arr.nbytes)/1e6:.1f} MB, rel_l2={rel:.5f}) "
                    f"[{total_streamed_bytes/1e9:.2f} GB @ {mb_s:.1f} MB/s]",
                    flush=True,
                )
            elif t.ndim == 2:
                N, K = shape
                assert N % 128 == 0 and K % 512 == 0, f"Unexpected 2D shape {shape} for {canon}"
                blocks, rel = pack_q4_1_nx(t)
                reordered = reorder_q4_1_for_dequant(blocks, vertical_blocks=2, interleave_bytes=0)
                f_bin.write(reordered.tobytes())
                q4_meta[canon] = {
                    "shape": [N, K],
                    "offset": bin_offset,
                    "nbytes": int(reordered.nbytes),
                    "rel_l2": round(rel, 6),
                }
                bin_offset += int(reordered.nbytes)
                rel_l2_list.append(rel)
                if idx % 20 == 0 or canon == "lm_head.weight" or idx == len(tensor_entries):
                    f_bin.flush()
                    elapsed = time.perf_counter() - t_start
                    mb_s = (total_streamed_bytes / 1e6) / max(elapsed, 1e-6)
                    print(
                        f"  [{idx:3d}/{len(tensor_entries)}] {canon} {shape} -> Q4_1 ({reordered.nbytes/1e6:.1f} MB, rel_l2={rel:.4f}) "
                        f"[{total_streamed_bytes/1e9:.2f} GB @ {mb_s:.1f} MB/s]",
                        flush=True,
                    )
            else:
                scalars[canon] = t.to(torch.float32).contiguous()

            del raw, t

    torch.save(scalars, scalars_path)

    elapsed = time.perf_counter() - t_start
    total_disk = (
        weights_bin_path.stat().st_size
        + embed_q_path.stat().st_size
        + embed_s_path.stat().st_size
        + scalars_path.stat().st_size
    )
    manifest = {
        "model_key": model_key,
        "arch": arch,
        "repo_id": repo_id,
        "format": "xdna2_deli_q4_1_v1",
        "quant_stats": {
            "num_q4_matrices": len(q4_meta),
            "mean_rel_l2": round(float(np.mean(rel_l2_list)), 6),
            "max_rel_l2": round(float(np.max(rel_l2_list)), 6),
            "weights_q4_1_bytes": bin_offset,
            "total_disk_bytes": total_disk,
            "streamed_bf16_bytes": total_streamed_bytes,
            "conversion_seconds": round(elapsed, 2),
        },
        "embed_q8_0": embed_meta,
        "scalars_keys": sorted(scalars.keys()),
        "q4_matrices": q4_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[{model_key}] DONE in {elapsed:.1f}s! Disk={total_disk/1e9:.2f} GB "
        f"(vs {total_streamed_bytes/1e9:.2f} GB BF16), mean Q4_1 rel_l2={manifest['quant_stats']['mean_rel_l2']:.5f}",
        flush=True,
    )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODEL_SPECS.keys()) + ["all"])
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    targets = list(MODEL_SPECS.keys()) if args.model == "all" else [args.model]
    for k in targets:
        convert_model(k, out_dir=args.out_dir if len(targets) == 1 else None, force=args.force)


if __name__ == "__main__":
    main()
