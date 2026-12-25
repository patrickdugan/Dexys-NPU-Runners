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
from typing import Any, Dict, List, Optional, Tuple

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
    "nanbeige4.2": {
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
    "nanbeige4.3": {
        "repo_id": "Nanbeige/Nanbeige4.3-3B",
        "dir_name": "nanbeige-4.3-3b-npu",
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
    "basil": {
        "repo_id": "Rhine-AI/basil-1b",
        "dir_name": "basil-1b-npu",
        "arch": "basil",
        "meta_files": [
            "config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/special_tokens_map.json",
            "tokenizer/chat_template.jinja",
        ],
    },
    "basil-tsd": {
        "repo_id": "Rhine-AI/basil-1b-tsd",
        "dir_name": "basil-1b-tsd-npu",
        "arch": "basil",
        "meta_files": [
            "config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/special_tokens_map.json",
            "tokenizer/chat_template.jinja",
        ],
    },
    "qwen3-embed-8b": {
        "repo_id": "Qwen/Qwen3-Embedding-8B",
        "dir_name": "qwen3-embedding-8b-npu",
        "arch": "qwen3_embed",
        "meta_files": [
            "config.json",
            "modules.json",
            "1_Pooling/config.json",
            "config_sentence_transformers.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
        ],
    },
    "theta-200m": {
        "repo_id": "weightspacelabs/theta-200M",
        "dir_name": "theta-200m-npu",
        "arch": "theta",
        "weights_subdir": "model",
        "meta_files": [
            "config.json",
            "model/config.json",
            "preprocessing/lape_config.json",
        ],
    },
    "theta-1b": {
        "repo_id": "weightspacelabs/theta-1B",
        "dir_name": "theta-1b-npu",
        "arch": "theta",
        "weights_subdir": "model",
        "meta_files": [
            "config.json",
            "model/config.json",
            "preprocessing/lape_config.json",
        ],
    },
    "theta-3b": {
        "repo_id": "weightspacelabs/theta-3B",
        "dir_name": "theta-3b-npu",
        "arch": "theta",
        "weights_subdir": "model",
        "meta_files": [
            "config.json",
            "model/config.json",
            "preprocessing/lape_config.json",
        ],
    },
    "nemotron-3.5-embed-1b": {
        "repo_id": "nvidia/Nemotron-3.5-Embed-1B-BF16",
        "dir_name": "nemotron-3.5-embed-1b-npu",
        "arch": "nemotron35_embed",
        "meta_files": [
            "config.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "modules.json",
            "1_Pooling/config.json",
            "config_sentence_transformers.json",
            "sentence_bert_config.json",
        ],
    },
    "nemotron-3.5-embed-8b": {
        "repo_id": "nvidia/Nemotron-3.5-Embed-8B-BF16",
        "dir_name": "nemotron-3.5-embed-8b-npu",
        "arch": "nemotron35_embed",
        "meta_files": [
            "config.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "modules.json",
            "1_Pooling/config.json",
            "config_sentence_transformers.json",
            "sentence_bert_config.json",
        ],
    },
    "nemotron-3-embed-1b": {
        "repo_id": "nvidia/Nemotron-3-Embed-1B-BF16",
        "dir_name": "nemotron-3-embed-1b-npu",
        "arch": "nemotron35_embed",
        "meta_files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "modules.json",
            "1_Pooling/config.json",
            "config_sentence_transformers.json",
            "sentence_bert_config.json",
        ],
    },
    "nemotron-3-embed-8b": {
        "repo_id": "nvidia/Nemotron-3-Embed-8B-BF16",
        "dir_name": "nemotron-3-embed-8b-npu",
        "arch": "nemotron35_embed",
        "meta_files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "modules.json",
            "1_Pooling/config.json",
            "config_sentence_transformers.json",
            "sentence_bert_config.json",
        ],
    },
    "huginn": {
        "repo_id": "tomg-group-umd/huginn-0125",
        "dir_name": "huginn-0125-npu",
        "arch": "huginn",
        "meta_files": [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ],
    },
    "huginn-0125": {
        "repo_id": "tomg-group-umd/huginn-0125",
        "dir_name": "huginn-0125-npu",
        "arch": "huginn",
        "meta_files": [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ],
    },
    "aleph-1b": {
        "repo_id": "AlephFunk/aleph-10b-stage-100m-checkpoints",
        "dir_name": "aleph-a-1b-npu",
        "arch": "aleph",
        "format": "aleph_v2_pt",
        "weights_subdir": "runs/dg_cuda_overnight_01_prime_v012/shard_104/v2_step_43144_dea91a630487",
        "tokenizer_repo": "HuggingFaceTB/SmolLM2-135M",
        "tokenizer_rev": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "meta_files": [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ],
    },
    "aleph-a-1b": {
        "repo_id": "AlephFunk/aleph-10b-stage-100m-checkpoints",
        "dir_name": "aleph-a-1b-npu",
        "arch": "aleph",
        "format": "aleph_v2_pt",
        "weights_subdir": "runs/dg_cuda_overnight_01_prime_v012/shard_104/v2_step_43144_dea91a630487",
        "tokenizer_repo": "HuggingFaceTB/SmolLM2-135M",
        "tokenizer_rev": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        "meta_files": [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ],
    },
    "hrm-text-1b": {
        "repo_id": "sapientinc/HRM-Text-1B",
        "dir_name": "hrm-text-1b-npu",
        "arch": "hrm_text",
        "meta_files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    },
    "hrm-1b": {
        "repo_id": "sapientinc/HRM-Text-1B",
        "dir_name": "hrm-text-1b-npu",
        "arch": "hrm_text",
        "meta_files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    },
    "qwen35-gimme": {
        "repo_id": "Qwen/Qwen3.5-0.8B",
        "dir_name": "qwen-gimme-60m-q2-ord-npu",
        "arch": "qwen35_gimme",
        "meta_files": [
            "config.json",
            "checkpoint_manifest.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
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
            if r.status_code == 404:
                r.raise_for_status()
            r.raise_for_status()
            return r.content
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                raise
            last_err = e
            time.sleep(min(1.0 * (attempt + 1), 6.0))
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


def _canonical_basil_name(name: str) -> str:
    if name == "backbone.tok_embeddings.embedding":
        return "model.embed_tokens.weight"
    if name == "backbone.output.weight":
        return "lm_head.weight"
    return name


def _canonical_qwen3_embed_name(name: str) -> str:
    if name == "embed_tokens.weight":
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name.startswith("layers."):
        return "model." + name
    return name


def _canonical_nemotron35_embed_name(name: str) -> str:
    if name in ("language_model.embed_tokens.weight", "embed_tokens.weight", "model.embed_tokens.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "language_model.norm.weight"
    if name.startswith("layers."):
        return "language_model." + name
    return name


def _canonical_huginn_name(name: str) -> str:
    if name == "transformer.wte.weight":
        return "model.embed_tokens.weight"
    return name


def _canonical_name(name: str, arch: str) -> str:
    if arch == "dory":
        return _canonical_dory_name(name)
    if arch == "basil":
        return _canonical_basil_name(name)
    if arch == "qwen3_embed":
        return _canonical_qwen3_embed_name(name)
    if arch == "nemotron35_embed":
        return _canonical_nemotron35_embed_name(name)
    if arch == "huginn":
        return _canonical_huginn_name(name)
    return name


def _is_basil_scalar_matrix(canon: str, shape: List[int]) -> bool:
    """Keep compact conditioning projections (adaLN_modulation, sigma_map, loop_map) exact in scalars.pt."""
    if len(shape) != 2:
        return True
    N, K = shape
    if "adaLN_modulation" in canon or "sigma_map" in canon or "loop_map" in canon:
        return True
    return not (N % 128 == 0 and K % 512 == 0)


def _is_theta_scalar_matrix(canon: str, shape: List[int]) -> bool:
    """Keep compact Theta IO, AdaLN, ConditionEmbedder & VAE sampler projections exact FP32 in scalars.pt."""
    if len(shape) != 2:
        return True
    N, K = shape
    if any(k in canon for k in ("input_layer", "output_layer", "adaln", "bottleneck", "sampler")):
        return True
    return not (N >= 512 and N % 512 == 0 and K >= 512 and K % 512 == 0)


def _read_local_safetensors_header(path: Path) -> Tuple[int, dict]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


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


def _find_zip_entry_range_remote(cdn_url: str, file_size: int, target_suffix: str = "/data/0") -> Tuple[int, int]:
    """Locate an uncompressed ZIP member's exact [start, end] byte range via 2 tiny HTTP Range calls."""
    tail_len = min(file_size, 8192)
    tail = _http_get_chunk(cdn_url, (file_size - tail_len, file_size - 1))
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("ZIP EOCD signature not found")
    cd_size, cd_off = struct.unpack_from("<II", tail, eocd + 12)
    if cd_off >= file_size - tail_len:
        cd = tail[cd_off - (file_size - tail_len) : cd_off - (file_size - tail_len) + cd_size]
    else:
        cd = _http_get_chunk(cdn_url, (cd_off, cd_off + cd_size - 1))
    pos = 0
    while pos + 46 <= len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        comp_method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_size, uncomp_size, fn_len, ex_len, cm_len = struct.unpack_from("<IIHHH", cd, pos + 20)
        lh_off = struct.unpack_from("<I", cd, pos + 42)[0]
        fname = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="ignore")
        if fname.endswith(target_suffix):
            if comp_method != 0:
                raise RuntimeError(f"Expected uncompressed ZIP_STORED for {fname}, got method={comp_method}")
            lh = _http_get_chunk(cdn_url, (lh_off, lh_off + 29))
            l_fn, l_ex = struct.unpack_from("<HH", lh, 26)
            data_start = lh_off + 30 + l_fn + l_ex
            return data_start, data_start + uncomp_size - 1
        pos += 46 + fn_len + ex_len + cm_len
    raise RuntimeError(f"ZIP entry ending with {target_suffix!r} not found")


def _convert_aleph_v2(
    model_key: str,
    spec: dict,
    out_dir: Path,
    force: bool = False,
    local_dir: Path | None = None,
) -> Path:
    """Stream-convert Data Goblin Aleph-A-1B v2 checkpoint (p0000.pt..p0127.pt) -> compact Q4_1/Q8_0.

    Uses HTTP Range ZIP central directory parsing so ONLY FP32 `weight` (archive/data/0) is downloaded,
    skipping optimizer moments `m`/`v` (~2.1x less network traffic, ~0.75 GB on disk).
    """
    import zipfile

    repo_id = spec["repo_id"]
    subdir = spec.get("weights_subdir", "")
    local_root = Path(local_dir).expanduser().resolve() if local_dir is not None else None
    hf_token = None if local_root is not None else _load_optional_hf_token()
    session = None if local_root is not None else _make_session(hf_token)
    auth_hdr = {"Authorization": f"Bearer {hf_token}"} if hf_token else None

    # 1. Fetch frozen SmolLM2 tokenizer
    tok_repo = spec.get("tokenizer_repo", "HuggingFaceTB/SmolLM2-135M")
    tok_rev = spec.get("tokenizer_rev", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")
    tok_base = f"https://huggingface.co/{tok_repo}/resolve/{tok_rev}"
    print(f"[{model_key}] Downloading SmolLM2 tokenizer files from {tok_repo}@{tok_rev[:8]}...", flush=True)
    for fn in spec["meta_files"]:
        dst = out_dir / fn
        if dst.exists() and dst.stat().st_size > 0 and not force:
            continue
        if local_root is not None and (local_root / fn).exists():
            dst.write_bytes((local_root / fn).read_bytes())
        else:
            try:
                data = _http_get_chunk(f"{tok_base}/{fn}")
                dst.write_bytes(data)
                print(f"  saved {fn} ({len(data)/1024:.1f} KB)", flush=True)
            except Exception as e:
                print(f"  optional {fn} skipped: {e}", flush=True)

    # 2. Load Aleph v2 manifest.json
    base_url = f"https://huggingface.co/{repo_id}/resolve/main" + (f"/{subdir}" if subdir else "")
    if local_root is not None:
        v2_man = json.loads((local_root / "manifest.json").read_text(encoding="utf-8"))
    else:
        v2_man = json.loads(_http_get_chunk(f"{base_url}/manifest.json", headers_extra=auth_hdr).decode("utf-8"))

    params = v2_man["parameters"]
    # Infer geometry directly from manifest parameter shapes
    embed_shape = next(p["shape"] for p in params if p["name"] == "embed.weight")
    vocab_size, width = int(embed_shape[0]), int(embed_shape[1])
    q_shape = next(p["shape"] for p in params if p["name"] == "blocks.0.q.weight")
    kp_shape = next(p["shape"] for p in params if p["name"] == "blocks.0.kp.weight")
    shell_ff = int(next(p["shape"][0] for p in params if p["name"] == "blocks.0.up.weight"))
    core_ff = int(next(p["shape"][0] for p in params if p["name"] == "blocks.1.up.weight"))
    n_blocks = max(int(p["name"].split(".")[1]) for p in params if p["name"].startswith("blocks.")) + 1
    head_dim = 128
    query_heads = width // head_dim
    kv_heads = int(kp_shape[0]) // head_dim

    aleph_cfg = {
        "model_type": "aleph_looped",
        "architectures": ["AlephForCausalLM"],
        "vocab_size": vocab_size,
        "hidden_size": width,
        "num_attention_heads": query_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "num_physical_blocks": n_blocks,
        "shell_and_answer_ff": shell_ff,
        "core_ff": core_ff,
        "core_passes": 2,
        "answer_passes": 1,
        "rope_base": 10000.0,
        "max_position_embeddings": 2048,
        "tie_word_embeddings": True,
        "source_step": v2_man.get("clocks", {}).get("global_step"),
        "source_positions": v2_man.get("absolute_positions"),
    }
    (out_dir / "config.json").write_text(json.dumps(aleph_cfg, indent=2) + "\n", encoding="utf-8")

    weights_bin_path = out_dir / "weights_q4_1.bin"
    embed_q_path = out_dir / "embed_q8_0.bin"
    embed_s_path = out_dir / "embed_q8_0_scales.bin"
    scalars_path = out_dir / "scalars.pt"

    q4_meta: Dict[str, dict] = {}
    scalars: Dict[str, torch.Tensor] = {}
    embed_meta: dict = {}
    rel_l2_list: List[float] = []
    bin_offset = 0
    total_streamed_bytes = 0
    t_start = time.perf_counter()

    def _pack_q4_matrix(sub_name: str, t_mat: torch.Tensor, f_bin) -> None:
        nonlocal bin_offset
        N_orig, K_orig = int(t_mat.shape[0]), int(t_mat.shape[1])
        N_pad = ((N_orig + 127) // 128) * 128
        K_pad = ((K_orig + 511) // 512) * 512
        if N_pad != N_orig or K_pad != K_orig:
            t_pad = torch.zeros((N_pad, K_pad), dtype=t_mat.dtype)
            t_pad[:N_orig, :K_orig] = t_mat
            t_mat = t_pad
        blocks, rel = pack_q4_1_nx(t_mat)
        reordered = reorder_q4_1_for_dequant(blocks, vertical_blocks=2, interleave_bytes=0)
        f_bin.write(reordered.tobytes())
        entry_m: dict = {
            "shape": [N_pad, K_pad],
            "offset": bin_offset,
            "nbytes": int(reordered.nbytes),
            "rel_l2": round(rel, 6),
        }
        if N_pad != N_orig or K_pad != K_orig:
            entry_m["orig_shape"] = [N_orig, K_orig]
        q4_meta[sub_name] = entry_m
        bin_offset += int(reordered.nbytes)
        rel_l2_list.append(rel)

    print(f"[{model_key}] Streaming FP32 weights only (skipping optimizer moments) for {len(params)} shards...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool, open(weights_bin_path, "wb") as f_bin:
        for idx, p in enumerate(params, 1):
            pname = p["name"]
            shape = [int(x) for x in p["shape"]]
            nbytes_w = int(np.prod(shape)) * 4
            if local_root is not None:
                with zipfile.ZipFile(local_root / p["file"], "r") as zf:
                    member = next(n for n in zf.namelist() if n.endswith("/data/0"))
                    raw = zf.read(member)
            else:
                assert session is not None
                cdn_url = _resolve_cdn_url(session, f"{base_url}/{p['file']}")
                b0, b1 = _find_zip_entry_range_remote(cdn_url, int(p["bytes"]), "/data/0")
                assert (b1 - b0 + 1) == nbytes_w, f"Size mismatch for {pname}: {b1-b0+1} vs {nbytes_w}"
                futs = _submit_tensor_chunks(pool, cdn_url, b0, b1, chunk_bytes=8 * 1024 * 1024)
                raw = _gather_chunks(futs, nbytes_w)

            total_streamed_bytes += len(raw)
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).reshape(shape)
            del raw

            if pname == "embed.weight":
                q_arr, s_arr, rel_e = _pack_embed_q8_0(t, group_size=32)
                embed_q_path.write_bytes(q_arr.tobytes())
                embed_s_path.write_bytes(s_arr.tobytes())
                embed_meta = {
                    "shape": shape,
                    "group_size": 32,
                    "q_bytes": q_arr.nbytes,
                    "s_bytes": s_arr.nbytes,
                    "rel_l2": round(rel_e, 6),
                }
                # Also pack tied lm_head.weight to Q4_1 for native on-NPU logit projection!
                _pack_q4_matrix("lm_head.weight", t, f_bin)
                elapsed = time.perf_counter() - t_start
                print(
                    f"  [{idx:3d}/{len(params)}] embed.weight {shape} -> Q8_0 (rel={rel_e:.5f}) + tied lm_head Q4_1 "
                    f"[{total_streamed_bytes/1e9:.2f} GB @ {(total_streamed_bytes/1e6)/max(elapsed,1e-6):.1f} MB/s]",
                    flush=True,
                )
            elif t.ndim == 2:
                _pack_q4_matrix(pname, t, f_bin)
                if idx % 15 == 0 or idx == len(params):
                    f_bin.flush()
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"  [{idx:3d}/{len(params)}] {pname} {shape} -> Q4_1 (rel={rel_l2_list[-1]:.4f}) "
                        f"[{total_streamed_bytes/1e9:.2f} GB @ {(total_streamed_bytes/1e6)/max(elapsed,1e-6):.1f} MB/s]",
                        flush=True,
                    )
            else:
                scalars[pname] = t.to(torch.float32).contiguous()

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
        "arch": "aleph",
        "repo_id": repo_id,
        "format": "xdna2_deli_q4_1_v1",
        "quant_stats": {
            "num_q4_matrices": len(q4_meta),
            "mean_rel_l2": round(float(np.mean(rel_l2_list)), 6),
            "max_rel_l2": round(float(np.max(rel_l2_list)), 6),
            "weights_q4_1_bytes": bin_offset,
            "total_disk_bytes": total_disk,
            "streamed_weight_bytes": total_streamed_bytes,
            "conversion_seconds": round(elapsed, 2),
        },
        "embed_q8_0": embed_meta,
        "scalars_keys": sorted(scalars.keys()),
        "q4_matrices": q4_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[{model_key}] DONE in {elapsed:.1f}s! Disk={total_disk/1e9:.2f} GB "
        f"(vs {total_streamed_bytes/1e9:.2f} GB FP32 weights), mean Q4_1 rel_l2={manifest['quant_stats']['mean_rel_l2']:.5f}",
        flush=True,
    )
    return out_dir


def convert_model(
    model_key: str,
    out_dir: Path | None = None,
    force: bool = False,
    local_dir: Path | None = None,
) -> Path:
    spec = MODEL_SPECS[model_key]
    repo_id = spec["repo_id"]
    arch = spec["arch"]
    out_dir = Path(out_dir) if out_dir else (DEFAULT_MODELS_ROOT / spec["dir_name"])
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        print(f"[{model_key}] Already converted at {out_dir} (use --force to reconvert)", flush=True)
        return out_dir

    if spec.get("format") == "aleph_v2_pt":
        return _convert_aleph_v2(model_key, spec, out_dir, force=force, local_dir=local_dir)

    local_root = Path(local_dir).expanduser().resolve() if local_dir is not None else None
    hf_token = None if local_root is not None else _load_optional_hf_token()
    session = None if local_root is not None else _make_session(hf_token)
    auth_hdr = {"Authorization": f"Bearer {hf_token}"} if hf_token else None
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    weights_subdir = spec.get("weights_subdir", "")
    weights_prefix = f"{weights_subdir}/" if weights_subdir else ""

    if local_root is not None:
        print(f"[{model_key}] Copying metadata & tokenizer files from local {local_root}...", flush=True)
        for fn in spec["meta_files"]:
            src = local_root / fn
            dst = out_dir / fn
            if not src.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size > 0 and not force:
                continue
            data = src.read_bytes()
            dst.write_bytes(data)
            print(f"  copied {fn} ({len(data)/1024:.1f} KB)", flush=True)
        idx_file = local_root / f"{weights_prefix}model.safetensors.index.json"
        if idx_file.exists():
            idx_json = json.loads(idx_file.read_text(encoding="utf-8"))
            shard_files = sorted({f"{weights_prefix}{v}" for v in idx_json["weight_map"].values()})
        else:
            shard_files = [f"{weights_prefix}model.safetensors"]
    else:
        print(f"[{model_key}] Downloading metadata & tokenizer files from {repo_id} (auth={'yes' if hf_token else 'anon'})...", flush=True)
        for fn in spec["meta_files"]:
            dst = out_dir / fn
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size > 0 and not force:
                continue
            try:
                data = _http_get_chunk(f"{base_url}/{fn}", headers_extra=auth_hdr)
                dst.write_bytes(data)
                print(f"  saved {fn} ({len(data)/1024:.1f} KB)", flush=True)
            except Exception as e:
                print(f"  optional {fn} skipped: {e}", flush=True)

        try:
            idx_raw = _http_get_chunk(f"{base_url}/{weights_prefix}model.safetensors.index.json", headers_extra=auth_hdr)
            idx_json = json.loads(idx_raw.decode("utf-8"))
            shard_files = sorted({f"{weights_prefix}{v}" for v in idx_json["weight_map"].values()})
        except Exception:
            shard_files = [f"{weights_prefix}model.safetensors"]

    # For models whose core config lives in a subfolder (e.g. Theta model/config.json), ensure top-level config.json has it
    if weights_subdir and (out_dir / weights_subdir / "config.json").exists():
        model_cfg = json.loads((out_dir / weights_subdir / "config.json").read_text(encoding="utf-8"))
        top_cfg_path = out_dir / "config.json"
        merged = json.loads(top_cfg_path.read_text(encoding="utf-8")) if top_cfg_path.exists() else {}
        merged.update(model_cfg)
        top_cfg_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    print(f"[{model_key}] Resolving headers for {len(shard_files)} shard(s)...", flush=True)
    tensor_entries: List[Tuple[str, str, str, str, int, int, int, List[int], str]] = []
    for sf in shard_files:
        if local_root is not None:
            src_path = str(local_root / sf)
            data_base, hdr = _read_local_safetensors_header(local_root / sf)
        else:
            assert session is not None
            src_path = _resolve_cdn_url(session, f"{base_url}/{sf}")
            data_base, hdr = _fetch_safetensors_header(src_path)
        for raw_name, meta in hdr.items():
            if raw_name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            canon = _canonical_name(raw_name, arch)
            tensor_entries.append(
                (canon, raw_name, sf, src_path, data_base + start, data_base + end - 1, end - start, meta["shape"], meta["dtype"])
            )

    tensor_entries.sort(key=lambda x: (x[2], x[4]))
    mode_desc = "Local disk streaming" if local_root is not None else "Pipelined 16-worker Range streaming"
    print(f"[{model_key}] {mode_desc} of {len(tensor_entries)} tensors...", flush=True)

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

    def _process_tensor(idx: int, canon: str, raw: bytes, shape: List[int], dtype_str: str, f_bin) -> None:
        nonlocal bin_offset, total_streamed_bytes, embed_meta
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
        elif (
            t.ndim == 2
            and not (arch == "basil" and _is_basil_scalar_matrix(canon, shape))
            and not (arch == "theta" and _is_theta_scalar_matrix(canon, shape))
        ):
            def _pack_and_write(sub_name: str, sub_t: torch.Tensor) -> None:
                nonlocal bin_offset
                N_orig, K_orig = int(sub_t.shape[0]), int(sub_t.shape[1])
                if arch == "huginn" and (N_orig % 128 != 0 or K_orig % 512 != 0):
                    N_pad = ((N_orig + 127) // 128) * 128
                    K_pad = ((K_orig + 511) // 512) * 512
                    t_pad = torch.zeros((N_pad, K_pad), dtype=sub_t.dtype)
                    t_pad[:N_orig, :K_orig] = sub_t
                    sub_t = t_pad
                else:
                    N_pad, K_pad = N_orig, K_orig
                    assert N_pad % 128 == 0 and K_pad % 512 == 0, f"Unexpected 2D shape {[N_orig, K_orig]} for {sub_name}"
                blocks, rel = pack_q4_1_nx(sub_t)
                reordered = reorder_q4_1_for_dequant(blocks, vertical_blocks=2, interleave_bytes=0)
                f_bin.write(reordered.tobytes())
                entry_m: dict = {
                    "shape": [N_pad, K_pad],
                    "offset": bin_offset,
                    "nbytes": int(reordered.nbytes),
                    "rel_l2": round(rel, 6),
                }
                if N_pad != N_orig or K_pad != K_orig:
                    entry_m["orig_shape"] = [N_orig, K_orig]
                q4_meta[sub_name] = entry_m
                bin_offset += int(reordered.nbytes)
                rel_l2_list.append(rel)
                if idx % 10 == 0 or sub_name == "lm_head.weight" or idx == len(tensor_entries):
                    f_bin.flush()
                    elapsed = time.perf_counter() - t_start
                    mb_s = (total_streamed_bytes / 1e6) / max(elapsed, 1e-6)
                    print(
                        f"  [{idx:3d}/{len(tensor_entries)}] {sub_name} {[N_orig, K_orig]}->{[N_pad, K_pad]} -> Q4_1 ({reordered.nbytes/1e6:.1f} MB, rel_l2={rel:.4f}) "
                        f"[{total_streamed_bytes/1e9:.2f} GB @ {mb_s:.1f} MB/s]",
                        flush=True,
                    )

            if arch == "huginn" and canon.endswith(".mlp.fc.weight"):
                # Split fused GatedMLP.fc [2*I, D] into gate_proj + up_proj for native on-NPU SwiGLU (act_mode=3)
                half = t.shape[0] // 2
                _pack_and_write(canon.replace(".mlp.fc.weight", ".mlp.gate_proj.weight"), t[:half].contiguous())
                _pack_and_write(canon.replace(".mlp.fc.weight", ".mlp.up_proj.weight"), t[half:].contiguous())
            elif arch == "hrm_text" and canon.endswith(".mlp.gate_up_proj.weight"):
                # Split fused SwiGLU gate_up_proj [2*I, D] into gate_proj + up_proj for native on-NPU SwiGLU (act_mode=3)
                half = t.shape[0] // 2
                _pack_and_write(canon.replace(".mlp.gate_up_proj.weight", ".mlp.gate_proj.weight"), t[:half].contiguous())
                _pack_and_write(canon.replace(".mlp.gate_up_proj.weight", ".mlp.up_proj.weight"), t[half:].contiguous())
            else:
                _pack_and_write(canon, t)
        else:
            # Keep 2D conditioning matrices (e.g., Basil adaLN_modulation) in exact BF16 to save disk; 1D scalars in FP32.
            if t.ndim >= 2 and dtype_str == "BF16":
                scalars[canon] = t.to(torch.bfloat16).contiguous()
            else:
                scalars[canon] = t.to(torch.float32).contiguous()

    if local_root is not None:
        open_shards: Dict[str, Any] = {}
        try:
            with open(weights_bin_path, "wb") as f_bin:
                for idx, (canon, raw_name, _sf, src_path, b0, b1, nbytes, shape, dtype_str) in enumerate(tensor_entries, 1):
                    fh = open_shards.get(src_path)
                    if fh is None:
                        fh = open(src_path, "rb")
                        open_shards[src_path] = fh
                    fh.seek(b0)
                    raw = fh.read(nbytes)
                    _process_tensor(idx, canon, raw, shape, dtype_str, f_bin)
        finally:
            for fh in open_shards.values():
                fh.close()
    else:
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
                    nb = entry[6]
                    if len(queue) > 0 and inflight_bytes + nb > max_inflight_bytes:
                        break
                    futs = _submit_tensor_chunks(pool, entry[3], entry[4], entry[5], chunk_bytes=8 * 1024 * 1024)
                    queue.append((next_submit + 1, entry, futs))
                    inflight_bytes += nb
                    next_submit += 1

            _refill()
            while queue:
                idx, (canon, raw_name, _sf, url, b0, b1, nbytes, shape, dtype_str), futs = queue.popleft()
                raw = _gather_chunks(futs, nbytes)
                inflight_bytes -= nbytes
                _refill()
                _process_tensor(idx, canon, raw, shape, dtype_str, f_bin)
                del raw

    torch.save(scalars, scalars_path)

    elapsed = time.perf_counter() - t_start
    total_disk = (
        weights_bin_path.stat().st_size
        + (embed_q_path.stat().st_size if embed_q_path.exists() else 0)
        + (embed_s_path.stat().st_size if embed_s_path.exists() else 0)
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
        "embed_q8_0": embed_meta if embed_meta else None,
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
    ap.add_argument("--local-dir", type=Path, default=None, help="Convert offline from a local HF checkpoint folder")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    targets = ["dory", "nanbeige", "basil"] if args.model == "all" else [args.model]
    for k in targets:
        convert_model(
            k,
            out_dir=args.out_dir if len(targets) == 1 else None,
            force=args.force,
            local_dir=args.local_dir if len(targets) == 1 else None,
        )


if __name__ == "__main__":
    main()
