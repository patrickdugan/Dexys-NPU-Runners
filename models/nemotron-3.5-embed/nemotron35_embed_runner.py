"""Standalone entrypoint / re-export for the NVIDIA Nemotron 3.5 Embed (1B & 8B) AMD XDNA2 NPU runner."""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.nemotron35_embed_runner import (  # noqa: E402, F401
    PIXTRAL_MEAN,
    PIXTRAL_STD,
    Nemotron35EmbedNPURunner,
    Nemotron35EmbedStats,
    Nemotron35Preprocessor,
    compute_ministral3_yarn_inv_freq,
    compute_pixtral_axial_rope,
    get_llama_4_attn_scale,
    load_pil_image,
    mark_nemotron_user_text,
    pixtral_resize_shape,
)

__all__ = [
    "PIXTRAL_MEAN",
    "PIXTRAL_STD",
    "Nemotron35EmbedNPURunner",
    "Nemotron35EmbedStats",
    "Nemotron35Preprocessor",
    "compute_ministral3_yarn_inv_freq",
    "compute_pixtral_axial_rope",
    "get_llama_4_attn_scale",
    "load_pil_image",
    "mark_nemotron_user_text",
    "pixtral_resize_shape",
]
