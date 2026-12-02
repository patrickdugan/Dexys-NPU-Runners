# Dexy's NPU Runners

AMD Ryzen AI XDNA2 (Strix Point, `aie2p`, 32 cores) local NPU runners, converters, and ANE-inspired deli-sliced execution engines — running from system RAM with **0 MiB discrete GPU VRAM**.

## Folder Layout (Sorted by Model)

| Folder | Model Family | Architecture & Execution Path |
|---|---|---|
| [`models/bonsai/`](models/bonsai/) | **Bonsai Qwen / Bonsai 2 / Bonsai 2.5** (`1.7B–27B`, ternary/1-bit GGUF) | GGUF → Q4NX packer + FastFlowLM XDNA2 runtime |
| [`models/dory-1.0-4b/`](models/dory-1.0-4b/) | **NVIDIA-Nemotron-Labs-Dory1.0-4B** | Looped nGPT I-R-O (`8 + 16×T + 8`) deli-sliced on XDNA2 (`dequant.xclbin` + `mm.xclbin`), OpenAI/Goose tool-calling server + *The Glass Loom* storyworld |
| [`models/nanbeige-4.2-3b/`](models/nanbeige-4.2-3b/) | **Nanbeige4.2-3B** | 32-layer dense transformer deli-sliced on XDNA2 (`dequant.xclbin` + `mm.xclbin`) with tail-slice intervention hooks |
| [`models/inkling-2-mini/`](models/inkling-2-mini/) | **Inkling-2-Mini ("Inky Mini")** (`128×1.8B` MoE + 3-loop `inkling2_loop`) | GGUF reader (`Q8_0` + `MXFP4` experts) + XDNA2 deli-sliced NPU adapter with `K`-aligned padding & MoE expert dispatch |
| [`shared/xdna2-deli-engine/`](shared/xdna2-deli-engine/) | **Shared XDNA2 Deli Engine** | Plain-C MSVC bridge (`xdna2_deli_npu.cpp`), Python ctypes XRT driver, Q4_1 quantizer/reorderer, deli hook bus, OpenAI/Goose HTTP server |

## Quick Setup

1. Install AMD Ryzen AI / XRT NPU drivers (`xrt_coreutil.dll`) and FastFlowLM signed AIE2P xclbins (`FLM_DIR` / `NPU_DELI_FLM_DIR`).
2. Build the native C++ deli bridge once:
   ```cmd
   cd shared\xdna2-deli-engine\native
   set FLM_DIR=C:\path\to\flm\extracted
   build.cmd
   ```
3. See each model folder's `README.md` for conversion, live NPU execution, and Goose/OpenAI serving commands.
