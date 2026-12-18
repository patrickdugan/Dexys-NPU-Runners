"""Standalone entrypoint / re-export for the Data Goblin Aleph-A-1B AMD XDNA2 NPU runner."""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.aleph_runner import (  # noqa: E402, F401
    AlephGenStats,
    AlephNPURunner,
    aleph_schedule,
    apply_aleph_rotary,
)

__all__ = [
    "AlephGenStats",
    "AlephNPURunner",
    "aleph_schedule",
    "apply_aleph_rotary",
]
