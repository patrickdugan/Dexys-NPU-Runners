# npu-deli-runner: ANE-Inspired Deli-Sliced AMD XDNA2 NPU Engine (Dory, Nanbeige 4.2/4.3 & Basil-1B)

Direct AMD Ryzen AI XDNA2 (`aie2p`, Strix Point 32-core NPU) engine for **NVIDIA-Nemotron-Labs-Dory1.0-4B**, **Nanbeige 4.2-3B / 4.3-3B** (Q4_1 checkpoint or direct `.gguf`), and **Basil-1B / Basil-1B-TSD** (looped block-diffusion DiT), running 100% in system RAM (`0 MiB` discrete GPU VRAM) with zero-recompilation mechanistic interpretability hooks (`DeliHookBus`).

## Highlights (Verified on Live AMD Ryzen AI 9 365 Strix Point NPU)
- **Zero-VRAM Execution:** `0 MiB` discrete GPU VRAM across all live AIE2P NPU hardware dispatches.
- **Looped Autoregressive & Block-Diffusion Support:**
  - **Dory 1.0-4B (`8+16×T+8`):** `cos = 0.999913`, up to `162.2 tok/s` (`B=512, l=1`) / `116.9 tok/s` (`B=512, l=2`).
  - **Nanbeige 4.2-3B & 4.3-3B (`22×T`):** `cos = 0.9970` (Q4_1) / `0.9932` (direct `Q4_K_M.gguf`), up to `305.9 tok/s` (`B=512, l=1`) / `94.8 tok/s` (`B=512, l=2`).
  - **Basil-1B & Basil-1B-TSD (`2+5×4+7` DUO `DuoDiT`, `block_size=32`):** Exact FP32 parity (`max_abs_err = 2.38e-06` vs official `DiTBackbone`), live NPU `cos = 0.999704`, complete DUO suite (`res`, `dag_order`, `dag_tree`, `gated_of`, `prefix_eb`, `ancestral`, continuous batched `bs=1..64`), **`7.39–7.93 tok/s`** (`res`, `l=4`), **`8.32–10.27 tok/s`** (`gated_of`, `l=2`), **`20.08–21.07 tok/s`** (`bs=16` continuous batched, `TPF=48.76`), `0.72 GB` disk footprint, `1.08–2.29 GB` RSS.
- **Zero-Disk-Blowup Converter:** 16-worker HTTP Range streaming straight from HuggingFace BF16 safetensors (or `--local-dir`) into compact `Q4_1`/`Q8_0` (`0.72 GB` Basil-1B, `2.64 GB` Dory, `2.83 GB` Nanbeige).

## Usage

```powershell
# Build native XDNA2 bridge (links against FastFlowLM v1.0.14 shipped DLLs & system XRT)
cmd /c native\build.cmd

# Stream-convert official HuggingFace weights directly into compact Q4_1/Q8_0
.\npu-deli.cmd convert dory
.\npu-deli.cmd convert nanbeige        # or nanbeige4.3
.\npu-deli.cmd convert basil           # or basil-tsd

# Generate on AMD XDNA2 NPU (supports elastic --loops)
.\npu-deli.cmd generate dory --prompt "The capital of France is" --loops 2 --max-tokens 24
.\npu-deli.cmd generate nanbeige --prompt "The capital of France is" --loops 2 --max-tokens 24
.\npu-deli.cmd generate basil --prompt "Solve for x: 3x^2 - 7x + 2 = 0." --basil-mode gated_of --loops 4 --max-tokens 64

# Run full BPD Studies 0-3 + EvalMath preflight
.\npu-deli.cmd bpd-study all --out-dir results
```
