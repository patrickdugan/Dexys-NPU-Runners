# Dory 1.0-4B — AMD XDNA2 Deli-Sliced NPU Runner

Runs [`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) (nGPT hypersphere I-R-O looped transformer: 8 Input + 16 Recurrent × `T` loops + 8 Output layers) directly on AMD Ryzen AI XDNA2 (`aie2p`) using `dequant.xclbin + mm.xclbin` from system RAM (`0 MiB` GPU VRAM).

## Highlights
- **Elastic loop depth (`--loops 1..4`)** and KV cache modes (`last_loop`, `per_loop`) with reusable 8-layer `DoryInputCheckpoint` for ANE-style deli-sliced mechinterp sweeps (1.72×–2.33× faster intervention replay).
- **OpenAI-compatible server with native Dory XML tool calling** (`<tool_call><function=...>`) tested end-to-end with **Goose 1.53.0**.
- **Included Goose + Dory NPU example:** [`examples/glass-loom-storyworld/`](examples/glass-loom-storyworld/) — *The Glass Loom* (`storyworld.json`, Goose-written `endings.json`, and playable CLI `play.py`), generated live across 1,259,168 XDNA2 NPU kernel dispatches (`0 MiB` GPU VRAM).
- **BPD Study results:** [`results/dory_bpd_npu_study.json`](results/dory_bpd_npu_study.json).

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "C:\path\to\npu-models"

# Convert BF16 checkpoint -> resident Q4_1 NPU checkpoint
python -m npu_deli.cli convert --model dory

# Serve OpenAI /v1/chat/completions for Goose (default: --mode fast = 0.22 CPU cores, pure RAM + XDNA2 NPU!)
python -u -m npu_deli.openai_server --model dory --mode fast --host 127.0.0.1 --port 18340 --loops 1 --kv-mode last_loop --max-tokens 1400

# Or run with full deli-sliced mechinterp hooks:
python -u -m npu_deli.openai_server --model dory --mode mechinterp --host 127.0.0.1 --port 18340 --loops 2
```

### Play the Dory-Authored Storyworld
```powershell
python examples\glass-loom-storyworld\play.py --validate
python examples\glass-loom-storyworld\play.py
```
