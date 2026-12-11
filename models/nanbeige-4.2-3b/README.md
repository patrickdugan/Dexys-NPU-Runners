# Nanbeige 4.2-3B & 4.3-3B — AMD XDNA2 Deli-Sliced NPU Runner

Runs [`Nanbeige/Nanbeige4.2-3B`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) (`rope_theta=70M`) and [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`rope_theta=120M`) — **22 physical layers × `T` recurrent loops** (`44` effective layers at default `T=2`, `3B` non-embedding parameters) — directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM**.

## Highlights
- **Fused XDNA2 Kernel Path (`mm_rtm2_glu.xclbin`):** On-chip Q4_K dequant + BFP16 8×-MAC + runtime-`M` (`64..512`), fused Q+K+V BOs (`3→1` XRT launch), **native on-NPU SwiGLU** (`act_mode=3`, `[up_32, gate_32]` tile interleave, `cos = 0.999999`), and C++ AVX2 fused RoPE/KV/GQA + streaming BF16 `lm_head` top-k.
- **Two Weight Formats:**
  1. Compact converted Q4_1/Q8_0 NPU checkpoint (`2.83 GB`, streamed directly from HF BF16 safetensors via `npu_deli.cli convert nanbeige` or `convert nanbeige4.3`).
  2. **Direct zero-copy `.gguf` loading** (`Q4_K_M`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`) via `NanbeigeGGUFWeightStore` and C++ `xdna2_pack_ggml_to_q4k` — zero conversion step, zero duplicate disk storage!
- **Elastic Loop Depth (`--loops 1..4`) & Deli-Sliced Mechinterp:** `DeliHookBus` captures/interventions at every layer & loop boundary (`45/45` sites at `loops=2`), plus `NanbeigeLoopCheckpoint` (`run_loop0_checkpoint` / `forward_from_loop0` / `forward_from_layer`) for 2× faster BPD sweeps.
- **Batched Parallel Rollouts (`B = 1..512`):** Up to **`305.9 tok/s`** (`loops=1, B=512`) and **`94.8 tok/s`** (`loops=2, B=512`) solo on Strix Point XDNA2 with `0 MiB` GPU VRAM.

## Live Hardware Verification (Strix Point XDNA2, `0 MiB` GPU VRAM)

| Variant & Format | Parity (`loops=2` vs CPU ref) | Top-1 (`"The capital of France is"`) | Deli Hooks | Solo Peak (`B=1` / `B=512`) | Contended Live Check (`B=64`) |
|---|---|---|---|---|---|
| **Nanbeige 4.2-3B** (Q4_1 NPU ckpt, `2.83 GB`) | `cos = 0.997023` | Exact **`'Paris'` (`9965`)** | `45/45` | `6.88` / **`305.9`** (`l=1`) · `3.76` / **`94.8`** (`l=2`) | `58.63 tok/s` (`l=1`) · `47.16 tok/s` (`l=2`) |
| **Nanbeige 4.3-3B** (Direct `Q4_K_M.gguf`) | `cos = 0.993200` | Exact **`'Paris'` (`9965`)** | `45/45` | — | **`128.25 tok/s`** (`l=1`) · **`60.99 tok/s`** (`l=2`, `0.13` CPU cores at `B=1`) |

Raw receipts: [`results/nanbeige42_npu_verification.json`](results/nanbeige42_npu_verification.json) · [`results/nanbeige43_gguf_npu_verification.json`](results/nanbeige43_gguf_npu_verification.json) · [`results/nanbeige_bpd_npu_study.json`](results/nanbeige_bpd_npu_study.json).

## Contents
- [`nanbeige_runner.py`](nanbeige_runner.py) — Synced re-export of `shared/xdna2-deli-engine/npu_deli/nanbeige_runner.py` (`NanbeigeNPURunner`, `NanbeigeGGUFWeightStore`, `NanbeigeLoopCheckpoint`).
- [`test_nanbeige_npu.py`](test_nanbeige_npu.py) — Live AMD XDNA2 NPU parity, `DeliHookBus` audit, and batched TPS verifier (supports both Q4_1 checkpoint folders and direct `.gguf` files).
- [`results/`](results/) — Live XDNA2 verification and BPD deli-slice study JSONs.

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "D:\bonsai-npu-models"

# Option A: Stream-convert HF BF16 -> compact 2.83 GB Q4_1 NPU checkpoint
python -m npu_deli.cli convert nanbeige        # Nanbeige/Nanbeige4.2-3B
python -m npu_deli.cli convert nanbeige4.3     # Nanbeige/Nanbeige4.3-3B

# Serve OpenAI /v1/chat/completions (default: --mode fast, 0 MiB GPU VRAM)
python -u -m npu_deli.openai_server --model nanbeige --mode fast --loops 2 --host 127.0.0.1 --port 18341

# Option B: Serve directly from a local GGUF file (zero conversion!)
python -u -m npu_deli.openai_server --model nanbeige4.3 --model-dir C:\path\to\Nanbeige4.3-3B-Q4_K_M.gguf --tokenizer-dir D:\bonsai-npu-models\nanbeige-4.2-3b-npu --mode fast --loops 2 --port 18341

# High-throughput batched rollouts (B=1..512)
python ..\..\shared\xdna2-deli-engine\batch_rollout_npu.py --model nanbeige --model-dir D:\bonsai-npu-models\nanbeige-4.2-3b-npu --batch 64 --loops 2 --tokens 64

# Live XDNA2 NPU parity & TPS verification
python -u test_nanbeige_npu.py --model-path D:\bonsai-npu-models\nanbeige-4.2-3b-npu --batch-sizes 1 64
```
