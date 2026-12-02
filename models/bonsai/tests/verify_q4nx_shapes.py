"""Verify generated Bonsai NPU2 model.q4nx tensor names, dtypes, and shapes."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path


def read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hlen).decode("utf-8"))


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python verify_q4nx_shapes.py <model.q4nx>")
        return 1
    p = Path(sys.argv[1])
    hdr = read_safetensors_header(p)
    keys = [k for k in sorted(hdr.keys()) if k != "__metadata__"]
    print(f"File: {p} ({p.stat().st_size / (1024**3):.3f} GiB), tensors={len(keys)}")
    for k in keys:
        if any(s in k for s in ("embed", "lm_head", "model.norm", "layers.0.", "layers.3.", "mtp.")):
            info = hdr[k]
            print(f"  {k:55s} dtype={info['dtype']:4s} shape={info['shape']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
