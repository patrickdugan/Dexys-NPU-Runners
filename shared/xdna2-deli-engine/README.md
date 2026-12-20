# npu-deli-runner: ANE-Inspired Deli-Sliced AMD XDNA2 NPU Engine (Dory, Nanbeige, Basil-1B, Qwen3-Embedding-8B & Theta)

Direct AMD Ryzen AI XDNA2 (`aie2p`, Strix Point 32-core NPU) engine for **NVIDIA-Nemotron-Labs-Dory1.0-4B**, **Nanbeige 4.2-3B / 4.3-3B** (Q4_1 checkpoint or direct `.gguf`), **Basil-1B / Basil-1B-TSD** (looped block-diffusion DiT), **Qwen3-Embedding-8B** (36-layer embedding encoder, Q4_1 or direct `.gguf`, OpenAI `/v1/embeddings`), and **Theta (`200M`/`1B`/`3B`)** (conditional weight-space VAE paired with local Qwen3 LAPE/description embeddings), running 100% in system RAM (`0 MiB` discrete GPU VRAM) with zero-recompilation mechanistic interpretability hooks (`DeliHookBus`).

## Highlights (Verified on Live AMD Ryzen AI 9 365 Strix Point NPU)
- **Zero-VRAM Execution:** `0 MiB` discrete GPU VRAM across all live AIE2P NPU hardware dispatches.
- **Looped Autoregressive, Block-Diffusion, Dense Embeddings & Weight-Space Models:**
  - **Dory 1.0-4B (`8+16×T+8`):** `cos = 0.999913`, up to `162.2 tok/s` (`B=512, l=1`) / `116.9 tok/s` (`B=512, l=2`).
  - **Huginn-0125 (`2+4×R+2` `3.5B` SandwichBlock):** Exact FP32 parity (`0.000e+00` vs official `RavenForCausalLM` prefill & KV decode), transparent `K`/`N` padding (`5280→5632`) + native on-NPU SwiGLU, live NPU `logit cos = 0.999940` (`119.6×` vs CPU, `13/13` hooks), elastic `R=1..32` (`1.77 / 1.10 / 0.75 / 0.26 tok/s`), `2.73 GB` disk (vs `15.65 GB` FP32), `2.20–2.43 GB` RSS.
  - **Data Goblin Aleph-A-1B (`14→24` looped LM, `shard_104` `11.309B`):** Exact FP32 parity (`0.000e+00` vs `DataGoblin` `Aleph`), Range-ZIP v2 weight-only converter (`0.74 GB` disk vs `7.82 GiB` v2 ckpt), fused QKV + native on-NPU SwiGLU + tied `lm_head`, live NPU `logit cos = 0.999905` (`58.4×` vs CPU, `25/25` hooks), **`2.11 tok/s`** at `R=2, S=1` (`0.73c`, `1.72 GB` RSS).
  - **Sapient HRM-Text-1B (`16L` L + `16L` H, `2×3 → 128` logical layers):** Exact FP32 parity (`5.96e-08` PrefixLM prefill / `2.98e-08` KV decode vs `transformers.HrmTextForCausalLM`), 100% 512-aligned fused `gqkv_proj` + native on-NPU SwiGLU, live `128`-layer NPU `logit cos = 0.999817` (`68.5×` vs CPU, `136/136` hooks), **`1.24–3.79 tok/s`** across `(2,3)..(1,1)`, `0.78 GB` disk, `1.95 GB` RSS.
  - **Nanbeige 4.2-3B & 4.3-3B (`22×T`):** `cos = 0.9970` (Q4_1) / `0.9932` (direct `Q4_K_M.gguf`), up to `305.9 tok/s` (`B=512, l=1`) / `94.8 tok/s` (`B=512, l=2`).
  - **Basil-1B & Basil-1B-TSD (`2+5×4+7` DUO `DuoDiT`, `block_size=32`):** Exact FP32 parity (`max_abs_err = 2.38e-06` vs official `DiTBackbone`), live NPU `cos = 0.999704`, complete DUO suite (`res`, `dag_order`, `dag_tree`, `gated_of`, `prefix_eb`, `ancestral`, continuous batched `bs=1..64`), **`7.39–7.93 tok/s`** (`res`, `l=4`), **`8.32–10.27 tok/s`** (`gated_of`, `l=2`), **`20.08–21.07 tok/s`** (`bs=16` continuous batched, `TPF=48.76`), `0.72 GB` disk footprint, `1.08–2.29 GB` RSS.
  - **Qwen3-Embedding-8B (`36` layers, `D=4096`):** Exact FP32 parity (`max_abs_err = 9.69e-08` packed / `5.96e-08` chunked KV), live 36-layer NPU `cos = 0.997739` (`217.0×` vs CPU), native on-NPU SwiGLU, packed varlen batching **`210.7–229.3 tok/s`** (`9.6–10.4 texts/s`), Matryoshka `32..4096`, direct `.gguf`, OpenAI `/v1/embeddings`, `5.00 GB` disk footprint, `stream_layers=True` low-RAM fallback, `DeliHookBus = 37/37`.
  - **NVIDIA Nemotron 3.5 Embed (`1B` & `8B` multimodal):** Exact FP32 parity (`0.000e+00` vs `transformers.Mistral3Model` across text, single-image+text, and multi-image packed), live `1B` end-to-end multimodal NPU `cos = 0.999585` (`26.5×` vs CPU, `42/42` hooks), NVIDIA NeMo multimodal retrieval `max_diff = 0.0074` vs BF16, packed varlen **`105.4–140.8 tok/s`** (`0.29–0.38c`, `1.09 GB` disk, OpenAI `/v1/embeddings`).
  - **Theta (`200M` / `1B` / `3B`):** Exact FP32 parity (`max_abs_err = 2.38e-07` enc / `4.77e-07` dec vs official `ThetaModel`), live 2048-tok window roundtrip on XDNA2 paired with live `qwen3-embedding-8b-npu` LAPE/description: `theta-200m` **`727.8 / 663.5 wt-tok/s`** (`0.16 GB` disk, `cos = 0.9995`, `3.06×` vs CPU, `17/17` hooks); `theta-1b` **`246.3 / 231.4 wt-tok/s`** (`0.66 GB` disk, `cos = 0.9913`, `4.17×` vs CPU, `33/33` hooks).
- **Zero-Disk-Blowup Converter:** 16-worker HTTP Range streaming straight from HuggingFace BF16/FP32 safetensors (or `--local-dir`) into compact `Q4_1`/`Q8_0` (`0.16 GB` Theta-200M, `0.66 GB` Theta-1B, `0.72 GB` Basil-1B, `2.64 GB` Dory, `2.83 GB` Nanbeige, `5.00 GB` Qwen3-Embedding-8B).

## Usage

```powershell
# Build native XDNA2 bridge (links against FastFlowLM v1.0.14 shipped DLLs & system XRT)
cmd /c native\build.cmd

# Stream-convert official HuggingFace weights directly into compact Q4_1/Q8_0
.\npu-deli.cmd convert dory
.\npu-deli.cmd convert nanbeige        # or nanbeige4.3
.\npu-deli.cmd convert basil           # or basil-tsd
.\npu-deli.cmd convert qwen3-embed-8b
.\npu-deli.cmd convert theta-200m      # or theta-1b, theta-3b

# Generate or embed on AMD XDNA2 NPU
.\npu-deli.cmd generate dory --prompt "The capital of France is" --loops 2 --max-tokens 24
.\npu-deli.cmd generate nanbeige --prompt "The capital of France is" --loops 2 --max-tokens 24
.\npu-deli.cmd generate basil --prompt "Solve for x: 3x^2 - 7x + 2 = 0." --basil-mode gated_of --loops 4 --max-tokens 64
.\npu-deli.cmd embed qwen3-embed-8b --text "What is the capital of China?" --text "The capital of China is Beijing." --dim 512

# Run full BPD Studies 0-3 + EvalMath preflight
.\npu-deli.cmd bpd-study all --out-dir results
```
