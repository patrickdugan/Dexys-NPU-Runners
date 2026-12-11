"""Standalone entrypoint / re-export for the Basil-1B DUO block-diffusion AMD XDNA2 NPU runner."""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.basil_runner import (  # noqa: E402, F401
    BASIL_BATCHED_MODES,
    BASIL_DAG_PRESETS,
    BASIL_DECODE_PRESETS,
    BasilBatchedKVCache,
    BasilBatchedStats,
    BasilChatTokenizer,
    BasilDuoNPURunner,
    BasilGenStats,
    BasilNPURunner,
    BasilX0KVCache,
    eb_accept_mask,
)

__all__ = [
    "BASIL_BATCHED_MODES",
    "BASIL_DAG_PRESETS",
    "BASIL_DECODE_PRESETS",
    "BasilBatchedKVCache",
    "BasilBatchedStats",
    "BasilChatTokenizer",
    "BasilDuoNPURunner",
    "BasilGenStats",
    "BasilNPURunner",
    "BasilX0KVCache",
    "eb_accept_mask",
]
