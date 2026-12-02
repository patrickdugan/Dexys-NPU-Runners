"""Convert PrismML Bonsai 2, Bonsai 2.5 (and Bonsai 1) GGUF models to AMD XDNA2 NPU2 packages.

Produces self-contained FastFlowLM v1.0.14 NPU2 model folders (model.q4nx, config.json,
tokenizer.json, tokenizer_config.json, chat_template.jinja) and registers them in
the runner's local `runtime/model_list.json` with `xclbin_folder` pointing to the
signed AMD Strix Point AIE2P xclbin bundles.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from .gguf_reader import BonsaiGGUFReader, GGML_TYPE_NAMES
from .q4nx_pack import (
    pack_q4_1_nx_from_fp32,
    pack_q4k_from_fp32,
    pack_q8nx_from_fp32,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FLM_RUNTIME_DIR = REPO_ROOT / "flm-bin" / "extracted"
MODELS_OUT_DIR = REPO_ROOT / "models"
RUNTIME_CONFIG_DIR = REPO_ROOT / "runtime"
LOCAL_QWEN35_TOK_DIR = Path(os.environ.get("BONSAI_QWEN35_TOK_DIR", str(Path.home() / "models" / "Qwen3.5-4B")))

# Known local Bonsai GGUF catalog (auto-discovered + aliases)
KNOWN_LOCAL_MODELS: Dict[str, str] = {
    "bonsai-2:2b": str(Path.home() / "models" / r"ternary-bonsai-2-2b\Ternary-Bonsai-2-2B-PTQ1_0.gguf"),
    "bonsai-2:4b": str(Path.home() / "models" / r"ternary-bonsai-2-4b\Ternary-Bonsai-2-4B-PTQ1_0.gguf"),
    "bonsai-2:9b": str(Path.home() / "models" / r"ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf"),
    "bonsai-2:27b": str(Path.home() / "models" / r"ternary-bonsai-2-27b\Ternary-Bonsai-2-27B-PTQ1_0.gguf"),
    "bonsai-2:27b-mtp": str(Path.home() / "models" / r"ternary-bonsai-2-27b\Ternary-Bonsai-2-27B-PTQ1_0-mtp25graft.gguf"),
    "bonsai-2.5:27b": str(Path.home() / "models" / r"ternary-bonsai-2.5-27b\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"),
    "bonsai-2.5:27b-mtp": str(Path.home() / "models" / r"ternary-bonsai-2.5-27b\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"),
    "bonsai-1:8b": str(Path.home() / "models" / r"bonsai-8b\Bonsai-8B-Q1_0.gguf"),
}


@dataclass
class BonsaiProfile:
    tag: str                    # e.g. "bonsai-2.5:27b-mtp"
    folder_name: str            # e.g. "Bonsai-2.5-27B-MTP-NPU2"
    flm_family: str             # "qwen3.5", "qwen3.8-mtp", or "qwen3"
    xclbin_folder: str          # e.g. "Qwen3.8-27B-NPU2"
    param_size: str             # e.g. "27B"
    footprint_gb: float
    default_ctx: int
    quant_label: str            # "Q4_K" or "Q4_1"
    has_mtp: bool = False
    tie_embeddings: bool = False
    embed_dtype: str = "Q8_0"   # "TIED", "BF16", "Q8_0"


def detect_profile(reader: BonsaiGGUFReader, tag_override: Optional[str] = None) -> BonsaiProfile:
    """Detect the exact NPU2 xclbin profile and FLM family from GGUF metadata."""
    arch = str(reader.kv.get("general.architecture", ""))
    basename = Path(reader.path).stem
    lower_name = basename.lower()

    if arch == "qwen35":
        n_embd = int(reader.kv["qwen35.embedding_length"])
        n_layers = int(reader.kv["qwen35.block_count"])
        n_mtp = int(reader.kv.get("qwen35.nextn_predict_layers", 0))
        has_mtp = n_mtp > 0 or ("blk.64.nextn.eh_proj.weight" in reader.tensors)
        tied = "output.weight" not in reader.tensors

        if n_embd == 2048 and n_layers == 24:
            tag = tag_override or "bonsai-2:2b"
            return BonsaiProfile(
                tag=tag,
                folder_name=_tag_to_folder(tag),
                flm_family="qwen3.5",
                xclbin_folder="Qwen3.5-2B-NPU2",
                param_size="2B",
                footprint_gb=1.9,
                default_ctx=32768,
                quant_label="Q4_K",
                has_mtp=False,
                tie_embeddings=tied,
                embed_dtype="TIED" if tied else "BF16",
            )
        if n_embd == 2560 and n_layers == 32:
            tag = tag_override or "bonsai-2:4b"
            return BonsaiProfile(
                tag=tag,
                folder_name=_tag_to_folder(tag),
                flm_family="qwen3.5",
                xclbin_folder="Qwen3.5-4B-NPU2",
                param_size="4B",
                footprint_gb=3.2,
                default_ctx=32768,
                quant_label="Q4_K",
                has_mtp=False,
                tie_embeddings=tied,
                embed_dtype="TIED" if tied else "BF16",
            )
        if n_embd == 4096 and n_layers == 32:
            tag = tag_override or "bonsai-2:9b"
            return BonsaiProfile(
                tag=tag,
                folder_name=_tag_to_folder(tag),
                flm_family="qwen3.5",
                xclbin_folder="Qwen3.5-9B-NPU2",
                param_size="9B",
                footprint_gb=7.6,
                default_ctx=32768,
                quant_label="Q4_K",
                has_mtp=False,
                tie_embeddings=tied,
                embed_dtype="BF16",
            )
        if n_embd == 5120 and n_layers in (64, 65):
            if tag_override:
                tag = tag_override
            else:
                ver = "bonsai-2.5" if ("2.5" in lower_name or "2_5" in lower_name) else "bonsai-2"
                tag = f"{ver}:27b-mtp" if has_mtp else f"{ver}:27b"
            return BonsaiProfile(
                tag=tag,
                folder_name=_tag_to_folder(tag),
                flm_family="qwen3.8-mtp",
                xclbin_folder="Qwen3.8-27B-NPU2",
                param_size="27B",
                footprint_gb=16.8,
                default_ctx=8192,
                quant_label="Q4_K",
                has_mtp=has_mtp,
                tie_embeddings=False,
                embed_dtype="Q8_0",
            )
        raise ValueError(f"Unsupported qwen35 geometry: n_embd={n_embd}, n_layers={n_layers}")

    if arch == "qwen3":
        n_embd = int(reader.kv["qwen3.embedding_length"])
        n_layers = int(reader.kv["qwen3.block_count"])
        if n_embd == 4096 and n_layers == 36:
            tag = tag_override or "bonsai-1:8b"
            return BonsaiProfile(
                tag=tag,
                folder_name=_tag_to_folder(tag),
                flm_family="qwen3",
                xclbin_folder="Qwen3-8B-NPU2",
                param_size="8B",
                footprint_gb=5.6,
                default_ctx=16384,
                quant_label="Q4_1",
                has_mtp=False,
                tie_embeddings=False,
                embed_dtype="BF16",
            )
        raise ValueError(f"Unsupported qwen3 geometry: n_embd={n_embd}, n_layers={n_layers}")

    raise ValueError(f"Unsupported GGUF architecture: {arch}")


def _tag_to_folder(tag: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", tag.replace(":", "-"))
    return f"{safe}-NPU2"


def _reorder_q_gate_rows(w: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Separate interleaved (n_heads, 2, head_dim) -> (2, n_heads, head_dim) rows."""
    r, c = w.shape
    g = r // (2 * head_dim)
    assert g * 2 * head_dim == r
    return w.reshape(g, 2, head_dim, c).permute(1, 0, 2, 3).contiguous().reshape(r, c)


def _reorder_v_rows(w: torch.Tensor, l_expand: int, l_qk_heads: int, head_dim: int) -> torch.Tensor:
    """Reorder tiled (expand, groups, head_dim) -> grouped (groups, expand, head_dim) rows."""
    if l_expand == 1:
        return w
    r, c = w.shape
    assert r == l_expand * l_qk_heads * head_dim
    return w.reshape(l_expand, l_qk_heads, head_dim, c).permute(1, 0, 2, 3).contiguous().reshape(r, c)


def _reorder_qkv_rows(w: torch.Tensor, l_qk_rows: int, l_expand: int, l_qk_heads: int, head_dim: int) -> torch.Tensor:
    if l_expand == 1:
        return w
    qk = w[:l_qk_rows]
    v = _reorder_v_rows(w[l_qk_rows:], l_expand, l_qk_heads, head_dim)
    return torch.cat([qk, v], dim=0).contiguous()


def _reorder_v_cols(w: torch.Tensor, l_expand: int, l_qk_heads: int, head_dim: int) -> torch.Tensor:
    """Reorder tiled columns (expand, groups, head_dim) -> grouped (groups, expand, head_dim)."""
    if l_expand == 1:
        return w
    r, c = w.shape
    assert c == l_expand * l_qk_heads * head_dim
    return w.reshape(r, l_expand, l_qk_heads, head_dim).permute(0, 2, 1, 3).contiguous().reshape(r, c)


def _reorder_head_rows(w: torch.Tensor, l_expand: int, l_qk_heads: int) -> torch.Tensor:
    if l_expand == 1:
        return w
    r, c = w.shape
    assert r == l_expand * l_qk_heads
    return w.reshape(l_expand, l_qk_heads, c).permute(1, 0, 2).contiguous().reshape(r, c)


def _reorder_head_vec(v: torch.Tensor, l_expand: int, l_qk_heads: int) -> torch.Tensor:
    if l_expand == 1:
        return v
    assert v.numel() == l_expand * l_qk_heads
    return v.reshape(l_expand, l_qk_heads).permute(1, 0).contiguous().reshape(-1)


def _build_qwen35_config_json(reader: BonsaiGGUFReader, profile: BonsaiProfile) -> dict:
    """Generate exact FLM NPU2 config.json (text-only, no vision tower)."""
    n_embd = int(reader.kv["qwen35.embedding_length"])
    n_ff = int(reader.kv["qwen35.feed_forward_length"])
    n_heads = int(reader.kv["qwen35.attention.head_count"])
    n_kv_heads = int(reader.kv["qwen35.attention.head_count_kv"])
    head_dim = int(reader.kv["qwen35.attention.value_length"])
    full_interval = int(reader.kv.get("qwen35.full_attention_interval", 4))
    n_layers_total = int(reader.kv["qwen35.block_count"])
    n_mtp = int(reader.kv.get("qwen35.nextn_predict_layers", 0))
    n_layers = n_layers_total - n_mtp if profile.flm_family == "qwen3.8-mtp" else n_layers_total
    rms_eps = float(reader.kv.get("qwen35.attention.layer_norm_rms_epsilon", 1e-6))
    rope_theta = int(round(float(reader.kv.get("qwen35.rope.freq_base", 10000000.0))))
    rope_dim = int(reader.kv.get("qwen35.rope.dimension_count", 64))
    conv_k = int(reader.kv.get("qwen35.ssm.conv_kernel", 4))
    l_qk_heads = int(reader.kv["qwen35.ssm.group_count"])
    l_head_dim = int(reader.kv["qwen35.ssm.state_size"])
    l_v_heads = int(reader.kv["qwen35.ssm.inner_size"]) // l_head_dim
    vocab_size = int(reader.tensors["token_embd.weight"].shape_row_major[0])
    sections = list(reader.kv.get("qwen35.rope.dimension_sections", [11, 11, 10, 0]))
    mrope_section = [int(x) for x in sections[:3]]

    layer_types = [
        "full_attention" if ((i + 1) % full_interval == 0) else "linear_attention"
        for i in range(n_layers)
    ]

    cfg: dict = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": full_interval,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": n_embd,
        "initializer_range": 0.02,
        "intermediate_size": n_ff,
        "layer_types": layer_types,
        "linear_conv_kernel_dim": conv_k,
        "linear_key_head_dim": l_head_dim,
        "linear_num_key_heads": l_qk_heads,
        "linear_num_value_heads": l_v_heads,
        "linear_value_head_dim": l_head_dim,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "model_type": "qwen3_5" if profile.flm_family == "qwen3.8-mtp" else "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": n_heads,
        "num_hidden_layers": n_layers,
        "num_key_value_heads": n_kv_heads,
        "rms_norm_eps": rms_eps,
        "tie_word_embeddings": profile.tie_embeddings,
        "use_cache": True,
        "vocab_size": vocab_size,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": mrope_section,
            "rope_type": "default",
            "rope_theta": rope_theta,
            "partial_rotary_factor": rope_dim / float(head_dim),
        },
        "bonsai_source_gguf": str(reader.path),
        "bonsai_hadamard_unrotated": bool(reader.hadamard.enabled),
    }

    if profile.flm_family == "qwen3.8-mtp":
        cfg.update(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "output_gate_type": "swish",
                "partial_rotary_factor": rope_dim / float(head_dim),
                "rope_theta": rope_theta,
                "image_token_id": 248056,
                "video_token_id": 248057,
                "vision_start_token_id": 248053,
                "vision_end_token_id": 248054,
                "language_model_only": True,
                "addr_qk": 1,
                "addr_kv": 1,
                "flm_version": "1.0.7",
            }
        )
    else:
        cfg.update(
            {
                "addr_qk": 53248,
                "addr_kv": 53536,
                "flm_version": "1.0.3",
                # Keep minimal vision_config metadata (without vision_model_weight)
                # so qwen3_5vl_npu's constructor never hits missing vision_config keys.
                "vision_config": {
                    "QWEN3_5_PATCH_SIZE": 16,
                    "QWEN3_5_IMAGE_MERGE_SIZE": 2,
                    "QWEN3_5_SPATIAL_MERGE_SIZE": 2,
                    "QWEN3_5_SHORTEST_EDGE": 65536,
                    "QWEN3_5_LONGEST_EDGE": 16777216,
                    "QWEN3_5_VISION_RESCALE_FACTOR": 0.00392156862745098,
                    "QWEN3_5_VISION_RESCALE_IMAGE_MEAN": 0.5,
                    "QWEN3_5_VISION_RESCALE_IMAGE_STD": 0.5,
                    "QWEN3_5_TEMPORAL_PATCH_SIZE": 2,
                },
            }
        )
    return cfg


def _build_qwen3_8b_config_json(reader: BonsaiGGUFReader) -> dict:
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 12288,
        "max_position_embeddings": 40960,
        "max_window_layers": 36,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": float(reader.kv.get("qwen3.attention.layer_norm_rms_epsilon", 1e-6)),
        "rope_scaling": None,
        "rope_theta": int(round(float(reader.kv.get("qwen3.rope.freq_base", 1000000.0)))),
        "sliding_window": None,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": 151936,
        "addr_qk": 9216,
        "addr_kv": 34816,
        "addr_l_begin_mha": 54272,
        "addr_l_end_mha": 25600,
        "addr_kk": 45056,
        "flm_version": "0.9.22",
        "bonsai_source_gguf": str(reader.path),
    }


def _download_file(url: str, dst: Path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        dst.write_bytes(r.read())


def _write_tokenizer_assets(reader: BonsaiGGUFReader, profile: BonsaiProfile, out_dir: Path):
    """Write tokenizer.json, tokenizer_config.json, and chat_template.jinja."""
    tok_json_dst = out_dir / "tokenizer.json"
    tok_cfg_dst = out_dir / "tokenizer_config.json"
    tmpl_dst = out_dir / "chat_template.jinja"

    if profile.flm_family in ("qwen3.5", "qwen3.8-mtp"):
        # Copy tokenizer.json from local Qwen3.5-4B if present, else fetch from FastFlowLM HF
        if (LOCAL_QWEN35_TOK_DIR / "tokenizer.json").exists():
            shutil.copy2(LOCAL_QWEN35_TOK_DIR / "tokenizer.json", tok_json_dst)
        else:
            _download_file(
                "https://huggingface.co/FastFlowLM/Qwen3.8-27B-NPU2/resolve/main/tokenizer.json",
                tok_json_dst,
            )

        # Build tokenizer_config.json with FLM's required eos_token_id list [248044, 248046, 248048]
        if (LOCAL_QWEN35_TOK_DIR / "tokenizer_config.json").exists():
            tc = json.loads((LOCAL_QWEN35_TOK_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
        else:
            _download_file(
                "https://huggingface.co/FastFlowLM/Qwen3.8-27B-NPU2/resolve/main/tokenizer_config.json",
                tok_cfg_dst,
            )
            tc = json.loads(tok_cfg_dst.read_text(encoding="utf-8"))

        tc["eos_token"] = "<|im_end|>"
        tc["eos_token_id"] = [248044, 248046, 248048]
        tc["bos_token"] = None
        tok_cfg_dst.write_text(json.dumps(tc, indent=2, ensure_ascii=False), encoding="utf-8")

        # Write chat template from GGUF (preserves Bonsai 2.5 reasoning template!)
        chat_tmpl = reader.kv.get("tokenizer.chat_template")
        if isinstance(chat_tmpl, str) and chat_tmpl.strip():
            tmpl_dst.write_text(chat_tmpl, encoding="utf-8")
        elif (LOCAL_QWEN35_TOK_DIR / "chat_template.jinja").exists():
            shutil.copy2(LOCAL_QWEN35_TOK_DIR / "chat_template.jinja", tmpl_dst)
    else:
        # Qwen3-8B (Bonsai-8B)
        base_url = "https://huggingface.co/FastFlowLM/Qwen3-8B-NPU2/resolve/main"
        _download_file(f"{base_url}/tokenizer.json", tok_json_dst)
        _download_file(f"{base_url}/tokenizer_config.json", tok_cfg_dst)
        chat_tmpl = reader.kv.get("tokenizer.chat_template")
        if isinstance(chat_tmpl, str) and chat_tmpl.strip():
            tmpl_dst.write_text(chat_tmpl, encoding="utf-8")


def _convert_qwen35_family(
    reader: BonsaiGGUFReader, profile: BonsaiProfile, out_dir: Path, verbose: bool = True
) -> Dict[str, float]:
    """Convert Bonsai 2 (2B/4B/9B/27B) or Bonsai 2.5 (27B / 27B-MTP) to Q4NX."""
    n_layers_total = int(reader.kv["qwen35.block_count"])
    n_mtp = int(reader.kv.get("qwen35.nextn_predict_layers", 0))
    mtp_layer_id = (n_layers_total - n_mtp) if (n_mtp > 0 and profile.flm_family == "qwen3.8-mtp") else None
    attn_head_dim = int(reader.kv["qwen35.attention.value_length"])
    l_head_dim = int(reader.kv["qwen35.ssm.state_size"])
    l_qk_heads = int(reader.kv["qwen35.ssm.group_count"])
    l_v_heads = int(reader.kv["qwen35.ssm.inner_size"]) // l_head_dim
    l_expand = l_v_heads // l_qk_heads
    l_qk_rows = 2 * l_qk_heads * l_head_dim

    q4nx: Dict[str, torch.Tensor] = {}
    q4k_errs: List[float] = []
    q8_errs: List[float] = []

    def is_full_attn(lid: int) -> bool:
        return f"blk.{lid}.attn_q.weight" in reader.tensors

    def mtp_prefix(lid: int) -> str:
        if mtp_layer_id is not None and lid == mtp_layer_id:
            return "model.mtp.layers.0"
        return f"model.layers.{lid}"

    # 1. Embeddings & LM Head
    if verbose:
        print(f"  [1/3] Embeddings & LM Head (embed_dtype={profile.embed_dtype}, tied={profile.tie_embeddings})...")
    emb_fp32 = reader.read_tensor_fp32("token_embd.weight", unrotate=True)
    if profile.tie_embeddings:
        lm_packed, err = pack_q8nx_from_fp32(emb_fp32)
        q4nx["lm_head.weight"] = lm_packed
        q8_errs.append(err)
        del emb_fp32
    else:
        if profile.embed_dtype == "Q8_0":
            emb_packed, err = pack_q8nx_from_fp32(emb_fp32)
            q4nx["model.embed_tokens.weight"] = emb_packed
            q8_errs.append(err)
        else:
            q4nx["model.embed_tokens.weight"] = emb_fp32.to(torch.bfloat16).contiguous()
        del emb_fp32
        gc.collect()

        out_fp32 = reader.read_tensor_fp32("output.weight", unrotate=True)
        lm_packed, err = pack_q8nx_from_fp32(out_fp32)
        q4nx["lm_head.weight"] = lm_packed
        q8_errs.append(err)
        del out_fp32
    gc.collect()

    # Final norm
    q4nx["model.norm.weight"] = reader.read_tensor_fp32("output_norm.weight", unrotate=False).to(torch.bfloat16).contiguous()

    # 2. Transformer layers (plus optional MTP block)
    n_convert_layers = n_layers_total if (mtp_layer_id is not None) else (n_layers_total - n_mtp)
    if verbose:
        print(f"  [2/3] Converting {n_convert_layers} blocks (l_expand={l_expand}, gdn_v_grouped={reader.hadamard.gdn_v_grouped})...")

    for lid in range(n_convert_layers):
        t0 = time.perf_counter()
        pfx = mtp_prefix(lid)
        full = is_full_attn(lid)

        # Shared norms
        q4nx[f"{pfx}.input_layernorm.weight"] = reader.read_tensor_fp32(
            f"blk.{lid}.attn_norm.weight", unrotate=False
        ).to(torch.bfloat16).contiguous()
        q4nx[f"{pfx}.post_attention_layernorm.weight"] = reader.read_tensor_fp32(
            f"blk.{lid}.post_attention_norm.weight", unrotate=False
        ).to(torch.bfloat16).contiguous()

        # MLP (always Q4_K)
        for gguf_suf, flm_suf in (
            ("ffn_gate.weight", "mlp.gate_proj.weight"),
            ("ffn_up.weight", "mlp.up_proj.weight"),
            ("ffn_down.weight", "mlp.down_proj.weight"),
        ):
            w = reader.read_tensor_fp32(f"blk.{lid}.{gguf_suf}", unrotate=True)
            packed, err = pack_q4k_from_fp32(w)
            q4nx[f"{pfx}.{flm_suf}"] = packed
            q4k_errs.append(err)
            del w

        if full:
            # Gated full attention
            wq = reader.read_tensor_fp32(f"blk.{lid}.attn_q.weight", unrotate=True)
            wq = _reorder_q_gate_rows(wq, attn_head_dim)
            q4nx[f"{pfx}.self_attn.q_proj.weight"], err = pack_q4k_from_fp32(wq)
            q4k_errs.append(err)
            del wq

            for gguf_suf, flm_suf in (
                ("attn_k.weight", "self_attn.k_proj.weight"),
                ("attn_v.weight", "self_attn.v_proj.weight"),
                ("attn_output.weight", "self_attn.o_proj.weight"),
            ):
                w = reader.read_tensor_fp32(f"blk.{lid}.{gguf_suf}", unrotate=True)
                q4nx[f"{pfx}.{flm_suf}"], err = pack_q4k_from_fp32(w)
                q4k_errs.append(err)
                del w

            q4nx[f"{pfx}.self_attn.q_norm.weight"] = reader.read_tensor_fp32(
                f"blk.{lid}.attn_q_norm.weight", unrotate=False
            ).to(torch.bfloat16).contiguous()
            q4nx[f"{pfx}.self_attn.k_norm.weight"] = reader.read_tensor_fp32(
                f"blk.{lid}.attn_k_norm.weight", unrotate=False
            ).to(torch.bfloat16).contiguous()

            # MTP extra projection & norms (on blk.64)
            if mtp_layer_id is not None and lid == mtp_layer_id:
                q4nx["model.mtp.pre_fc_norm_embedding.weight"] = reader.read_tensor_fp32(
                    f"blk.{lid}.nextn.enorm.weight", unrotate=False
                ).to(torch.bfloat16).contiguous()
                q4nx["model.mtp.pre_fc_norm_hidden.weight"] = reader.read_tensor_fp32(
                    f"blk.{lid}.nextn.hnorm.weight", unrotate=False
                ).to(torch.bfloat16).contiguous()
                q4nx["model.mtp.norm.weight"] = reader.read_tensor_fp32(
                    f"blk.{lid}.nextn.shared_head_norm.weight", unrotate=False
                ).to(torch.bfloat16).contiguous()
                w_eh = reader.read_tensor_fp32(f"blk.{lid}.nextn.eh_proj.weight", unrotate=True)
                q4nx["model.mtp.fc.weight"], err = pack_q4k_from_fp32(w_eh)
                q4k_errs.append(err)
                del w_eh
        else:
            # Linear attention (Gated DeltaNet)
            w_gate = reader.read_tensor_fp32(f"blk.{lid}.attn_gate.weight", unrotate=True)
            w_gate = _reorder_v_rows(w_gate, l_expand, l_qk_heads, l_head_dim)
            q4nx[f"{pfx}.self_attn.gate_proj.weight"], err = pack_q4k_from_fp32(w_gate)
            q4k_errs.append(err)
            del w_gate

            w_qkv = reader.read_tensor_fp32(f"blk.{lid}.attn_qkv.weight", unrotate=True)
            w_qkv = _reorder_qkv_rows(w_qkv, l_qk_rows, l_expand, l_qk_heads, l_head_dim)
            q4nx[f"{pfx}.linear_attn.qkv_proj.weight"], err = pack_q4k_from_fp32(w_qkv)
            q4k_errs.append(err)
            del w_qkv

            ssm_out_name = f"blk.{lid}.ssm_out.weight"
            w_out = reader.read_tensor_fp32(ssm_out_name, unrotate=True)
            # PrismML `gdn_v_grouped=True` already stores ssm_out in grouped (g, q, p) order!
            already_grouped = (
                reader.hadamard.enabled
                and reader.hadamard.gdn_v_grouped
                and ssm_out_name in reader.hadamard.weight_names
            )
            if not already_grouped:
                w_out = _reorder_v_cols(w_out, l_expand, l_qk_heads, l_head_dim)
            q4nx[f"{pfx}.linear_attn.ssm_out_proj.weight"], err = pack_q4k_from_fp32(w_out)
            q4k_errs.append(err)
            del w_out

            # ssm_alpha & ssm_beta: emit BOTH BF16 prefill copy and Q8_0 decode copy
            for gguf_suf, flm_base in (
                ("ssm_alpha.weight", "linear_attn.ssm_alpha_proj"),
                ("ssm_beta.weight", "linear_attn.ssm_beta_proj"),
            ):
                w_ab = reader.read_tensor_fp32(f"blk.{lid}.{gguf_suf}", unrotate=True)
                w_ab = _reorder_head_rows(w_ab, l_expand, l_qk_heads)
                q4nx[f"{pfx}.{flm_base}.bf16.weight"] = w_ab.to(torch.bfloat16).contiguous()

                # Decode Q8_0 copy requires multiple-of-32 rows
                if w_ab.shape[0] < 32:
                    # 2B (Hv=16): duplicate rows 2x -> 32 (matches FastFlowLM qwen35.py)
                    rep = (32 + w_ab.shape[0] - 1) // w_ab.shape[0]
                    w_ab_pad = w_ab.repeat(rep, 1)[:32].contiguous()
                elif w_ab.shape[0] % 32 != 0:
                    # 27B (Hv=48): zero-pad rows -> 64 (matches FastFlowLM qwen38.py)
                    pad = (-w_ab.shape[0]) % 32
                    w_ab_pad = F.pad(w_ab, (0, 0, 0, pad), "constant", 0.0).contiguous()
                else:
                    w_ab_pad = w_ab
                q4nx[f"{pfx}.{flm_base}.weight"], err = pack_q8nx_from_fp32(w_ab_pad)
                q8_errs.append(err)
                del w_ab, w_ab_pad

            # ssm_conv1d: (conv_dim, 4) -> reorder v rows -> transpose to (4, conv_dim) BF16
            w_conv = reader.read_tensor_fp32(f"blk.{lid}.ssm_conv1d.weight", unrotate=False)
            w_conv = _reorder_qkv_rows(w_conv, l_qk_rows, l_expand, l_qk_heads, l_head_dim)
            q4nx[f"{pfx}.linear_attn.ssm_conv1d.weight"] = w_conv.T.to(torch.bfloat16).contiguous()
            del w_conv

            # ssm_norm (BF16), ssm_a (F32), ssm_dt.bias (F32)
            q4nx[f"{pfx}.linear_attn.ssm_norm.weight"] = reader.read_tensor_fp32(
                f"blk.{lid}.ssm_norm.weight", unrotate=False
            ).to(torch.bfloat16).contiguous()
            q4nx[f"{pfx}.linear_attn.ssm_a"] = _reorder_head_vec(
                reader.read_tensor_fp32(f"blk.{lid}.ssm_a", unrotate=False), l_expand, l_qk_heads
            ).to(torch.float32).contiguous()
            q4nx[f"{pfx}.linear_attn.ssm_dt.bias"] = _reorder_head_vec(
                reader.read_tensor_fp32(f"blk.{lid}.ssm_dt.bias", unrotate=False), l_expand, l_qk_heads
            ).to(torch.float32).contiguous()

        if verbose and ((lid + 1) % 4 == 0 or lid == n_convert_layers - 1):
            dt = time.perf_counter() - t0
            print(
                f"    block {lid + 1:2d}/{n_convert_layers} ({'MTP ' if lid == mtp_layer_id else ('ATTN' if full else 'GDN ')}) "
                f"| last={dt:.2f}s | mean Q4_K relL2={np.mean(q4k_errs):.5f}",
                flush=True,
            )
            gc.collect()

    if verbose:
        print(f"  [3/3] Writing {len(q4nx)} tensors to {out_dir / 'model.q4nx'} ...")
    save_file(q4nx, str(out_dir / "model.q4nx"))
    del q4nx
    gc.collect()

    return {
        "mean_q4k_rel_l2": float(np.mean(q4k_errs)) if q4k_errs else 0.0,
        "max_q4k_rel_l2": float(np.max(q4k_errs)) if q4k_errs else 0.0,
        "mean_q8_rel_l2": float(np.mean(q8_errs)) if q8_errs else 0.0,
    }


def _convert_qwen3_8b(
    reader: BonsaiGGUFReader, profile: BonsaiProfile, out_dir: Path, verbose: bool = True
) -> Dict[str, float]:
    """Convert Bonsai-8B-Q1_0.gguf (Qwen3-8B, 1-bit g128) -> Qwen3-8B-NPU2 Q4_1."""
    n_layers = int(reader.kv["qwen3.block_count"])
    target_vocab = 151936
    q4nx: Dict[str, torch.Tensor] = {}
    q41_errs: List[float] = []

    if verbose:
        print("  [1/3] Embeddings & LM Head (padding vocab -> 151936)...")
    emb = reader.read_tensor_fp32("token_embd.weight", unrotate=True)
    if emb.shape[0] < target_vocab:
        emb = F.pad(emb, (0, 0, 0, target_vocab - emb.shape[0]), "constant", 0.0)
    q4nx["model.embed_tokens.weight"] = emb.to(torch.bfloat16).contiguous()
    del emb

    out_w = reader.read_tensor_fp32("output.weight", unrotate=True)
    if out_w.shape[0] < target_vocab:
        out_w = F.pad(out_w, (0, 0, 0, target_vocab - out_w.shape[0]), "constant", 0.0)
    q4nx["lm_head.weight"], err = pack_q4_1_nx_from_fp32(out_w, parallel_size=16, keep_block_in_2d=False)
    q41_errs.append(err)
    del out_w

    q4nx["model.norm.weight"] = reader.read_tensor_fp32("output_norm.weight", unrotate=False).to(torch.bfloat16).contiguous()

    if verbose:
        print(f"  [2/3] Converting {n_layers} Qwen3-8B blocks...")
    for lid in range(n_layers):
        pfx = f"model.layers.{lid}"
        for gguf_suf, flm_suf in (
            ("attn_norm.weight", "input_layernorm.weight"),
            ("ffn_norm.weight", "post_attention_layernorm.weight"),
            ("attn_q_norm.weight", "self_attn.q_norm.weight"),
            ("attn_k_norm.weight", "self_attn.k_norm.weight"),
        ):
            q4nx[f"{pfx}.{flm_suf}"] = reader.read_tensor_fp32(
                f"blk.{lid}.{gguf_suf}", unrotate=False
            ).to(torch.bfloat16).contiguous()

        for gguf_suf, flm_suf in (
            ("attn_q.weight", "self_attn.q_proj.weight"),
            ("attn_k.weight", "self_attn.k_proj.weight"),
            ("attn_v.weight", "self_attn.v_proj.weight"),
            ("attn_output.weight", "self_attn.o_proj.weight"),
            ("ffn_gate.weight", "mlp.gate_proj.weight"),
            ("ffn_up.weight", "mlp.up_proj.weight"),
            ("ffn_down.weight", "mlp.down_proj.weight"),
        ):
            w = reader.read_tensor_fp32(f"blk.{lid}.{gguf_suf}", unrotate=True)
            q4nx[f"{pfx}.{flm_suf}"], err = pack_q4_1_nx_from_fp32(w, parallel_size=16, keep_block_in_2d=False)
            q41_errs.append(err)
            del w

        if verbose and ((lid + 1) % 9 == 0 or lid == n_layers - 1):
            print(f"    block {lid + 1:2d}/{n_layers} | mean Q4_1 relL2={np.mean(q41_errs):.5f}")

    if verbose:
        print(f"  [3/3] Writing {len(q4nx)} tensors to {out_dir / 'model.q4nx'} ...")
    save_file(q4nx, str(out_dir / "model.q4nx"))
    del q4nx
    gc.collect()
    return {"mean_q4_1_rel_l2": float(np.mean(q41_errs)), "max_q4_1_rel_l2": float(np.max(q41_errs))}


def register_in_model_list(profile: BonsaiProfile, out_dir: Path) -> Path:
    """Register converted Bonsai model into our self-contained runtime/model_list.json."""
    RUNTIME_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    ml_path = RUNTIME_CONFIG_DIR / "model_list.json"
    mi_path = RUNTIME_CONFIG_DIR / "model_info.json"

    if ml_path.exists():
        data = json.loads(ml_path.read_text(encoding="utf-8"))
    else:
        base_ml = FLM_RUNTIME_DIR / "model_list.json"
        data = json.loads(base_ml.read_text(encoding="utf-8"))

    if not mi_path.exists() and (FLM_RUNTIME_DIR / "model_info.json").exists():
        shutil.copy2(FLM_RUNTIME_DIR / "model_info.json", mi_path)

    group, size_tag = profile.tag.split(":", 1)
    models = data.setdefault("models", {})
    group_dict = models.setdefault(group, {})

    files = ["config.json", "model.q4nx", "tokenizer.json", "tokenizer_config.json"]
    if (out_dir / "chat_template.jinja").exists():
        files.append("chat_template.jinja")

    labels = ["reasoning", "tool-calling"]
    if profile.has_mtp:
        labels.append("speculative")

    q4nx_bytes = (out_dir / "model.q4nx").stat().st_size if (out_dir / "model.q4nx").exists() else 0

    entry = {
        "tools": True,
        "supported_platforms": ["aie2p"],
        "name": profile.folder_name,
        "xclbin_folder": profile.xclbin_folder,
        "url": f"local://{out_dir.as_posix()}",
        "file_url": f"local://{out_dir.as_posix()}",
        "size": q4nx_bytes,
        "flm_min_version": "1.0.7" if profile.flm_family == "qwen3.8-mtp" else "1.0.3",
        "files": files,
        "vlm": False,
        "default_context_length": profile.default_ctx,
        "max_prefill_len": 4096,
        "details": {
            "format": "NPU2",
            "family": profile.flm_family,
            "think": True,
            "think_toggleable": True,
            "parameter_size": profile.param_size,
            "quantization_level": profile.quant_label,
        },
        "label": labels,
        "footprint": round(q4nx_bytes / (1024 ** 3), 2) if q4nx_bytes else profile.footprint_gb,
    }
    if profile.flm_family == "qwen3.8-mtp":
        entry["max_bench_length"] = 8192

    group_dict[size_tag] = entry
    ml_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return ml_path


def convert_bonsai_gguf(
    gguf_path: str,
    tag_override: Optional[str] = None,
    models_dir: Path = MODELS_OUT_DIR,
    storage_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Tuple[BonsaiProfile, Path, Dict[str, float]]:
    """Full end-to-end conversion from a Bonsai GGUF to a ready-to-run AMD NPU2 folder.

    If `storage_dir` is given (or auto-selected when C: has less free space than the
    target model needs and D: has enough), writes the files under `storage_dir/<folder>`
    and creates a transparent NTFS directory junction at `models_dir/<folder>`.
    """
    t_start = time.perf_counter()
    with BonsaiGGUFReader(gguf_path) as reader:
        profile = detect_profile(reader, tag_override=tag_override)
        models_dir.mkdir(parents=True, exist_ok=True)
        link_dir = models_dir / profile.folder_name

        # Auto-offload large 27B packages to $BONSAI_NPU_MODELS_DIR if C: lacks headroom
        if storage_dir is None and not link_dir.exists():
            free_gb = shutil.disk_usage(models_dir).free / (1024 ** 3)
            need_gb = profile.footprint_gb + 1.5
            d_root = Path(os.environ.get("BONSAI_NPU_MODELS_DIR", str(Path.home() / "bonsai-npu-models")))
            if free_gb < need_gb and Path("D:\\").exists():
                d_free_gb = shutil.disk_usage("D:\\").free / (1024 ** 3)
                if d_free_gb >= need_gb:
                    storage_dir = d_root

        if storage_dir is not None:
            real_dir = Path(storage_dir) / profile.folder_name
            real_dir.mkdir(parents=True, exist_ok=True)
            if not link_dir.exists():
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(link_dir), str(real_dir)],
                    check=True,
                    capture_output=True,
                )
            out_dir = real_dir
        else:
            link_dir.mkdir(parents=True, exist_ok=True)
            out_dir = link_dir

        if verbose:
            print("=" * 76, flush=True)
            print(f"Converting {Path(gguf_path).name}", flush=True)
            print(f"  Tag           : {profile.tag}", flush=True)
            print(f"  FLM Family    : {profile.flm_family} (xclbin: {profile.xclbin_folder})", flush=True)
            print(f"  Hadamard      : v{reader.hadamard.version}, block={reader.hadamard.block_size}, "
                  f"gdn_v_grouped={reader.hadamard.gdn_v_grouped}, tied={reader.hadamard.tied_output}", flush=True)
            print(f"  Output Folder : {out_dir}" + (f" (junction: {link_dir})" if out_dir != link_dir else ""), flush=True)

        if profile.flm_family in ("qwen3.5", "qwen3.8-mtp"):
            metrics = _convert_qwen35_family(reader, profile, out_dir, verbose=verbose)
            cfg = _build_qwen35_config_json(reader, profile)
        elif profile.flm_family == "qwen3":
            metrics = _convert_qwen3_8b(reader, profile, out_dir, verbose=verbose)
            cfg = _build_qwen3_8b_config_json(reader)
        else:
            raise ValueError(f"Unsupported family {profile.flm_family}")

        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        _write_tokenizer_assets(reader, profile, out_dir)

    ml_path = register_in_model_list(profile, out_dir)
    elapsed = time.perf_counter() - t_start
    q4nx_gb = (out_dir / "model.q4nx").stat().st_size / (1024 ** 3)
    metrics["elapsed_sec"] = round(elapsed, 2)
    metrics["q4nx_gib"] = round(q4nx_gb, 3)

    if verbose:
        print(f"  Done in {elapsed:.1f}s | model.q4nx={q4nx_gb:.3f} GiB | metrics={metrics}")
        print(f"  Registered in {ml_path}")
    return profile, out_dir, metrics
