"""Standalone entrypoint / re-export for the Nanbeige 4.2-3B & 4.3-3B AMD XDNA2 NPU runner.

Delegates directly to `shared/xdna2-deli-engine/npu_deli/nanbeige_runner.py` so this folder
always stays 100% synced with the fused `mm_rtm2_glu`, native on-NPU SwiGLU, C++ AVX2 batched
GQA (`B=1..512`), and direct `.gguf` loader optimizations.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.gguf_store import NanbeigeGGUFWeightStore  # noqa: E402, F401
from npu_deli.nanbeige_runner import (  # noqa: E402, F401
    NanbeigeLoopCheckpoint,
    NanbeigeNPURunner,
)

__all__ = [
    "NanbeigeGGUFWeightStore",
    "NanbeigeLoopCheckpoint",
    "NanbeigeNPURunner",
]
