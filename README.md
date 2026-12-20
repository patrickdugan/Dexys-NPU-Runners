# Dexy's NPU Runners

AMD Ryzen AI XDNA2 (Strix Point, `aie2p`, 32 cores) local NPU runners, converters, and ANE-inspired deli-sliced execution engines — running from system RAM with **0 MiB discrete GPU VRAM**.

## Folder Layout (Sorted by Model)

| Folder | Model Family | Architecture & Execution Path | Optimized Vanilla Decode TPS (`turbo`) |
|---|---|---|---:|
| [`models/bonsai/`](models/bonsai/) | **Bonsai Qwen / Bonsai 2 / Bonsai 2.5** (`1.7B–27B`) | GGUF → Q4NX packer + FastFlowLM fused XDNA2 runtime (`--pmode turbo`) | **`28.48`** (2B) / **`15.97`** (4B) / **`9.49`** (9B) / **`2.11`** (27B) |
| [`models/nanbeige-4.2-3b/`](models/nanbeige-4.2-3b/) | **Nanbeige 4.2-3B & 4.3-3B** (`22×T` looped) | Fused `mm_rtm2_glu.xclbin` (Q4_K + BFP16 8×-MAC + fused QKV + **native on-NPU SwiGLU**) + C++ AVX2 batched GQA + direct `.gguf` loader + deli hooks | **`6.88`** (`B=1`) / **`305.9`** (`B=512`, `l=1`) · **`3.76`** (`B=1`) / **`94.8`** (`B=512`, `l=2`) |
| [`models/basil-1b/`](models/basil-1b/) | **Basil-1B & Basil-1B-TSD** (`2+5×4+7` looped **DUO** block-diffusion `DuoDiT`) | Fused `mm_rtm2_glu.xclbin` (100% 512-aligned Q4_K + BFP16, exact compact/per-token `adaLN` + `DiagonalWrite` + `LoopholeNorm` + complete DUO suite: `res`, `dag_order`, `dag_tree`, `gated_of`, `prefix_eb`, `ancestral` + continuous batching `bs=1..64`) + deli hooks | **`7.39–7.93`** (`res`, `l=4`) · **`8.32–10.27`** (`gated_of`, `l=2`) · **`21.07`** (`bs=16` continuous batched) |
| [`models/dory-1.0-4b/`](models/dory-1.0-4b/) | **NVIDIA-Nemotron-Labs-Dory1.0-4B** (`8+16×T+8` nGPT) | Fused `mm_rtm2_glu.xclbin` (Q4_K + BFP16 8×-MAC + fused QKVG/GU BOs) + C++ AVX2 batched GQA + OpenAI/Goose server | **`4.93`** (`B=1`) / **`162.2`** (`B=512`, `l=1`) · **`2.91`** (`B=1`) / **`116.9`** (`B=512`, `l=2`) |
| [`models/huginn-0125/`](models/huginn-0125/) | **Huginn-0125** (`2+4×R+2` `3.5B` SandwichBlock looped LM) | Fused `mm_rtm2_glu.xclbin` (transparent `K`/`N` zero-padding `5280→5632`, fused `Wqkv` + **native on-NPU SwiGLU** + `qk_bias` + complex RoPE + elastic `R=1..64` + OpenAI/Goose server + deli hooks) | **`1.77`** (`R=1`) · **`1.10`** (`R=4`) · **`0.75`** (`R=8`) · **`0.26`** (`R=32`, `132` blk) |
| [`models/aleph-1b/`](models/aleph-1b/) | **Data Goblin Aleph-A-1B** (`14→24` weight-tied looped LM) | Fused `mm_rtm2_glu.xclbin` (Range-ZIP v2 weight-only converter `0.74 GB`, fused QKV + **native on-NPU SwiGLU** + tied `lm_head` + interleaved RoPE + elastic `(R,S)` + OpenAI/Goose server + deli hooks) | **`2.11`** (`R=2`, `24` blk) · **`2.04`** (`R=1`) · **`1.39`** (`R=3`) |
| [`models/hrm-text-1b/`](models/hrm-text-1b/) | **Sapient HRM-Text-1B** (`16L` L + `16L` H → `128` logical layers) | Fused `mm_rtm2_glu.xclbin` (100% 512-aligned fused `gqkv_proj` sigmoid-gated attn + **native on-NPU SwiGLU** + PrefixLM bidirectional prompt mask + elastic `(H,L)` cycles + OpenAI server + deli hooks) | **`3.79`** (`1×1`, `32`L) · **`1.52`** (`2×2`, `96`L) · **`1.24`** (`2×3`, `128`L) |
| [`models/qwen3-embedding-8b/`](models/qwen3-embedding-8b/) | **Qwen3-Embedding-8B** (`36`-layer `4096`-dim dense encoder) | Fused `mm_rtm2_glu.xclbin` (100% 512-aligned Q4_K + BFP16 + fused QKV + **native on-NPU SwiGLU** + packed varlen batching + chunked `32K` KV + Matryoshka `32..4096` + direct `.gguf` + OpenAI `/v1/embeddings` + Theta LAPE helpers + deli hooks) | **`210.7–229.3 tok/s`** (`9.6–10.4 texts/s` packed varlen, `217×` vs CPU) |
| [`models/nemotron-3.5-embed/`](models/nemotron-3.5-embed/) | **NVIDIA Nemotron 3.5 Embed (`1B` / `8B`)** (`24L` Pixtral vision + `16L/34L` bidirectional Ministral3) | Fused `mm_rtm2_glu.xclbin` (100% 512-aligned vision + projector + bidirectional text Q4_K + BFP16 + fused QKV + **native on-NPU SwiGLU** + 2D axial RoPE + YaRN + Llama-4 scaling + OpenAI `/v1/embeddings` + deli hooks) | **`105.4–140.8 tok/s`** (`1B` text, `0.29–0.38c`, multimodal `26.5×` vs CPU, `0.0074` max diff vs BF16) |
| [`models/theta/`](models/theta/) | **Theta (`200M` / `1B` / `3B`)** (weight-space conditional VAE) | Fused `mm_rtm2_glu.xclbin` (100% 512-aligned Q4_K + BFP16 `M=512` exact tiling, exact FP32 `adaLN`/ConditionEmbedder/sampler, self-contained `ThetaTokenizer` + live on-NPU Qwen3 LAPE/description + deli hooks) | **`727.8 / 663.5`** (`200M` enc/dec wt-tok/s) · **`246.3 / 231.4`** (`1B` enc/dec wt-tok/s) |
| [`models/inkling-2-mini/`](models/inkling-2-mini/) | **Inkling-2-Mini ("Inky Mini")** (`128×1.8B` MoE + `3`-loop) | Direct GGUF (`NVFP4`/`Q5_K`/`Q8_0`) → multi-threaded C++ Q4_K packer + `mm_rtm2_glu` + FLM native backend | **`0.257`** (`p=1`, `gguf-fast`) / **`0.174`** (`p=3`, `gguf-fast`) |
| [`models/voltron-1.2-mini/`](models/voltron-1.2-mini/) | **Voltron 1.2 Mini** (LFM3-1.7B + 3.035B conditional memory) | Experimental shared RTM2 Q4_K projection bridge; CPU BF16 reference and host n-gram memory | Hardware validation pending |
| [`shared/xdna2-deli-engine/`](shared/xdna2-deli-engine/) | **Shared XDNA2 Deli Engine** | Plain-C MSVC bridge (`xdna2_deli_npu.cpp`), fused `mm_rtm2_glu` & legacy `dequant+mm` drivers, C++ Q4_K/GGML packers, deli hook bus, OpenAI/Goose server | — |
| [`benchmarks/`](benchmarks/) | **Vanilla Rollout TPS Benchmarks** | Reproducible before-vs-after TPS suite & JSON results across all models (`0 MiB` GPU VRAM) | See [`benchmarks/README.md`](benchmarks/README.md) |

## Execution Modes

| Mode | Flag | Target Workload | Host CPU Usage & Performance |
|---|---|---|---|
| **Fast / Non-Mechinterp** | `--mode fast` (default in `openai_server.py`) / `fast_npu.py` | Pure RAM + AMD XDNA2 NPU inference: fused `mm_rtm2_glu.xclbin`, fused-N sibling BOs, native on-NPU SwiGLU, XDNA2 `turbo` clock mode, pre-allocated FP32 KV cache, `1` passive host thread | **`0.36–0.55` CPU cores**, **`0 MiB` GPU VRAM**, **~20–22× faster decode** vs legacy `dequant+mm` (`3.8–6.9 tok/s` Nanbeige, `2.9–4.9 tok/s` Dory) |
| **Mechinterp / Deli-Sliced** | `--mode mechinterp` / `fast_mode=False` | BPD probing, activation patching, loop-depth & steering sweeps with `DeliHookBus` at every projection boundary | Full `DeliHookBus` hooks + **`113–182 tok/s`** batched 256-token prefill on `mm_rtm2_glu`, **`0 MiB` GPU VRAM** |

## Quick Setup

1. Install AMD Ryzen AI / XRT NPU drivers (`xrt_coreutil.dll`, `xrt-smi`) and FastFlowLM signed AIE2P xclbins (`FLM_DIR` / `NPU_DELI_FLM_DIR`, including `D3-Edge-NPU2\mm_rtm2_glu.xclbin`).
2. Build the native C++ deli bridge once:
   ```cmd
   cd shared\xdna2-deli-engine\native
   set FLM_DIR=C:\path\to\flm\extracted
   build.cmd
   ```
3. See each model folder's `README.md` and [`benchmarks/README.md`](benchmarks/README.md) for conversion, live NPU execution, benchmarking, and Goose/OpenAI serving commands.
