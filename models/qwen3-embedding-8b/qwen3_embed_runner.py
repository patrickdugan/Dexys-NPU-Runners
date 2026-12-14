"""Standalone entrypoint / re-export for the Qwen3-Embedding-8B AMD XDNA2 NPU runner."""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.gguf_store import Qwen3EmbeddingGGUFWeightStore  # noqa: E402, F401
from npu_deli.qwen3_embed_runner import (  # noqa: E402, F401
    DEFAULT_RETRIEVAL_INSTRUCT,
    THETA_LAYER_PROMPT,
    Qwen3EmbeddingNPURunner,
    Qwen3EmbeddingTokenizer,
    Qwen3EmbedStats,
    format_qwen3_instruct,
    theta_layer_string,
)

__all__ = [
    "DEFAULT_RETRIEVAL_INSTRUCT",
    "THETA_LAYER_PROMPT",
    "Qwen3EmbeddingGGUFWeightStore",
    "Qwen3EmbeddingNPURunner",
    "Qwen3EmbeddingTokenizer",
    "Qwen3EmbedStats",
    "format_qwen3_instruct",
    "theta_layer_string",
]
