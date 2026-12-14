"""Standalone entrypoint / re-export for the Theta (200M / 1B / 3B) AMD XDNA2 NPU runner."""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "shared" / "xdna2-deli-engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from npu_deli.theta_runner import (  # noqa: E402, F401
    THETA_LAYER_PROMPT,
    ThetaDecodedModel,
    ThetaEncodedModel,
    ThetaLAPEStore,
    ThetaNPURunner,
    ThetaTokenizer,
    ThetaWindow,
    attach_theta_signals,
    make_theta_windows,
    prepare_theta_description,
    prepare_theta_lape,
    stitch_theta_windows,
    theta_layer_string,
)

__all__ = [
    "THETA_LAYER_PROMPT",
    "ThetaDecodedModel",
    "ThetaEncodedModel",
    "ThetaLAPEStore",
    "ThetaNPURunner",
    "ThetaTokenizer",
    "ThetaWindow",
    "attach_theta_signals",
    "make_theta_windows",
    "prepare_theta_description",
    "prepare_theta_lape",
    "stitch_theta_windows",
    "theta_layer_string",
]
