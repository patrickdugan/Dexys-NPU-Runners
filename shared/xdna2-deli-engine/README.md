# npu-deli-runner: ANE-Inspired Deli-Sliced AMD XDNA2 NPU Runner for Dory & Nanbeige

Direct AMD Ryzen AI XDNA2 (`aie2p`, Strix Point 32-core NPU) runner for **NVIDIA-Nemotron-Labs-Dory1.0-4B** and **Nanbeige4.2-3B**, applying Apple Neural Engine (ANE) deli-slicing (`maderix/ANE`, `Orion`, `ANEMLL`) to run real pretrained looped transformers 100% in system RAM (`0 MiB` discrete GPU VRAM) with zero-recompilation mechanistic interpretability hooks for [`MoralityLabAI/BPD`](https://github.com/MoralityLabAI/BPD).

## Highlights (Verified on Live AMD Ryzen AI 9 365 Strix Point NPU)
- **Zero-VRAM Execution:** `0 MiB` RTX 5080 VRAM delta across `>100,000` live AIE2P NPU hardware dispatches.
- **Speedup:** `9.66×` over CPU on Dory 1.0-4B (`48.57 tok/s` batched), `19.11×` over CPU on Nanbeige 4.2-3B (`65.69 tok/s` batched), and **`15.7–19.3 s` per 64-root × 4-arm BPD causal sweep** via 8-layer deli-slice Coda checkpointing.
- **Full-Vocab Native Parity:** Dory `cos = 0.999749` (`KL = 0.00011`, `top5 = 5/5`); Nanbeige `cos = 0.998062` (`KL = 0.000855`, `top5 = 5/5`).
- **Zero-Disk-Blowup Converter:** 16-worker HTTP Range streaming straight from HuggingFace BF16 safetensors into compact `Q4_1`/`Q8_0` (`2.64 GB` Dory, `2.83 GB` Nanbeige).

## Usage

```powershell
# Build native XDNA2 bridge (links against FastFlowLM v1.0.14 shipped DLLs & system XRT)
cmd /c native\build.cmd

# Stream-convert official HuggingFace weights directly into compact Q4_1/Q8_0
.\npu-deli.cmd convert dory
.\npu-deli.cmd convert nanbeige

# Generate on AMD XDNA2 NPU (supports elastic --loops 1..4)
.\npu-deli.cmd generate dory --prompt "The capital of France is" --loops 2 --max-tokens 24
.\npu-deli.cmd generate nanbeige --prompt "The capital of France is" --loops 2 --max-tokens 24

# Run full BPD Studies 0-3 + EvalMath preflight
.\npu-deli.cmd bpd-study all --out-dir results
```
