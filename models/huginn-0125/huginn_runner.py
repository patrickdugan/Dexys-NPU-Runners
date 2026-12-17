"""Standalone entrypoint / re-export for the Huginn-0125 AMD XDNA2 NPU runner."""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.huginn_runner import (  # noqa: E402, F401
    HuginnGenStats,
    HuginnNPURunner,
    apply_huginn_rotary,
    format_huginn_chat,
    precompute_huginn_freqs_cis,
)

__all__ = [
    "HuginnGenStats",
    "HuginnNPURunner",
    "apply_huginn_rotary",
    "format_huginn_chat",
    "precompute_huginn_freqs_cis",
]
