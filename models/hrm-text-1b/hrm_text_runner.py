"""Standalone entrypoint / re-export for the Sapient HRM-Text-1B AMD XDNA2 NPU runner."""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.hrm_text_runner import (  # noqa: E402, F401
    HRM_CONDITION_TOKENS,
    HrmTextGenStats,
    HrmTextNPURunner,
    apply_hrm_rotary,
    build_prefix_lm_mask,
    format_hrm_prompt,
)

__all__ = [
    "HRM_CONDITION_TOKENS",
    "HrmTextGenStats",
    "HrmTextNPURunner",
    "apply_hrm_rotary",
    "build_prefix_lm_mask",
    "format_hrm_prompt",
]
