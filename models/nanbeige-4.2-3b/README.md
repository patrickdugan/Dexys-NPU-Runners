# Nanbeige 4.2-3B — AMD XDNA2 Deli-Sliced NPU Runner

Runs [`Nanbeige/Nanbeige4.2-3B`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) (32-layer dense transformer) directly on AMD Ryzen AI XDNA2 (`aie2p`) via `dequant.xclbin + mm.xclbin` from system RAM (`0 MiB` GPU VRAM), with per-slice mechinterp hooks (`resid_pre`, `attn_out`, `resid_mid`, `mlp_out`, `resid_post`) and prefix/tail-slice checkpoint replay.

## Contents
- [`nanbeige_runner.py`](nanbeige_runner.py) — Deli-sliced NPU runner (also importable from `shared/xdna2-deli-engine/npu_deli/nanbeige_runner.py`).
- [`results/nanbeige_bpd_npu_study.json`](results/nanbeige_bpd_npu_study.json) — Live XDNA2 NPU validation and BPD deli-slice benchmark results.

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "C:\path\to\npu-models"

# Convert BF16 checkpoint -> Q4_1 NPU checkpoint
python -m npu_deli.cli convert --model nanbeige

# Serve OpenAI /v1/chat/completions
python -u -m npu_deli.openai_server --model nanbeige --host 127.0.0.1 --port 18341
```
