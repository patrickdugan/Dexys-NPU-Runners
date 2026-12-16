# NVIDIA Nemotron 3.5 Embed (`1B` & `8B`) — AMD XDNA2 Multimodal NPU Runner

Runs [`nvidia/Nemotron-3.5-Embed-1B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16) (`1.55B` multimodal) and [`nvidia/Nemotron-3.5-Embed-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16) (`8.38B` multimodal) — plus text-only [`nvidia/Nemotron-3-Embed-1B-BF16`](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16) / [`8B-BF16`](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16) — directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM**.

Supports **text, document page images (charts, tables, infographics), and combined image + text** retrieval across 34 text / 18 image languages via a self-contained multimodal pipeline (no `transformers` import at runtime, no CUDA).

## Architecture & Why Nemotron 3.5 Embed Fits XDNA2 Natively

Every single 2D linear projection across all three modules (`PixtralVisionModel`, `Mistral3MultiModalProjector`, and bidirectional `Ministral3Model`) is **100% 512-aligned** (`0` padding on `mm_rtm2_glu.xclbin`):

| Module | `Nemotron-3.5-Embed-1B` | `Nemotron-3.5-Embed-8B` | XDNA2 Execution |
|---|---|---|---|
| **Vision Tower (`Pixtral`, `24` L)** | `D=1024`, `16H`, `Dh=64`, `inter=4096`, `patch=14`, 2D axial RoPE | Identical (`24` L, `D=1024`) | Exact FP32 `patch_conv` + fused QKV `[3072,1024]` + native on-NPU SwiGLU `[4096,1024]` (`act_mode=3`), `512`-row tiled |
| **Multimodal Projector (`Mistral3`)** | `RMSNorm(1024)` → `2×2` merge `[1024,4096]` → `linear_1 [2048,1024]` → `GELU` → `linear_2 [2048,2048]` | `linear_1 [4096,1024]` → `GELU` → `linear_2 [4096,4096]` | All 3 projections quantized Q4_1 on XDNA2 |
| **Text Backbone (`Ministral3`, bidirectional `is_causal=False`)** | `16` L, `D=2048`, `24Q/8KV`, `Dh=128`, `inter=6144` (`qkv=[5120,2048]`, `o=[2048,3072]`) | `34` L, `D=4096`, `32Q/8KV`, `Dh=128`, `inter=14336` (`qkv=[6144,4096]`, `o=[4096,4096]`) | Fused QKV + native on-NPU SwiGLU + YaRN RoPE + Llama-4 scaling + packed varlen (`M <= 512`) + `512`-row tiling up to `32K` |
| **Pooling & Prompts** | Mean pooling + L2 norm + optional Matryoshka (`--dim`) | Mean pooling + L2 norm + optional Matryoshka (`--dim`) | Exact `nemo-mistral-retrieval-v1` template (`query:` / `passage:`) |

## Live Hardware Verification (Strix Point XDNA2, `0 MiB` Process GPU VRAM)

See [`results/nemotron_35_embed_1b_npu_verification.json`](results/nemotron_35_embed_1b_npu_verification.json):

- **Exact FP32 architectural parity vs `transformers.Mistral3Model`:**
  - Text-only bidirectional + YaRN RoPE + Llama-4 scaling: **`max_abs_err = 0.000e+00`**
  - Multimodal single-image + text (`Pixtral` + `Mistral3MultiModalProjector` + `Ministral3`): **`max_abs_err = 0.000e+00`**
  - Multi-image packed block-diagonal vision attention: **`max_abs_err = 0.000e+00`**
- **Checkpoint conversion (`1B`):** `3.11 GB` BF16 → **`1.09 GB`** on disk (`embed Q8_0 rel_l2 = 0.00537`, `mean Q4_1 rel_l2 = 0.07957`).
- **Per-shape live XDNA2 (`mm_rtm2_glu`, `M=64`) vs CPU Q4_1 parity across all 11 shapes:**
  - Vision tower: `vis_qkv_fused = 0.999889`, `vis_o_proj = 0.999940`, `vis_swiglu_fused = 0.999889`, `vis_down_proj = 0.999947`
  - Multimodal projector: `mm_patch_merger = 0.999956`, `mm_linear_1 = 0.999949`, `mm_linear_2 = 0.999943`
  - Text backbone: `lm_qkv_fused = 0.999930`, `lm_o_proj = 0.999936`, `lm_swiglu_fused = 0.999814`, `lm_down_proj = 0.999939`
- **Full end-to-end multimodal (24L Vision + Projector + 16L Bidirectional Text) NPU vs CPU Q4_1 parity:**
  - **`cos = 0.999585`**, **`4.73 s` NPU vs `125.29 s` CPU (`26.5×` speedup)**, `163` NPU dispatches, **`DeliHookBus = 42/42` hook sites captured**.
- **Official NVIDIA NeMo multimodal retrieval benchmark (`"What is NVIDIA NeMo Framework?"` vs `nemo-llm-mm-stack.png` + text):**

| Document | Modality | Live XDNA2 Q4_1 Cosine | Official NVIDIA 1B BF16 Ref | Abs Diff |
|---|---|---:|---:|---:|
| `nemo_image_text` | Image + Text | **`0.5274`** | `0.5217` | `0.0057` |
| `nemo_text` | Text only | **`0.4600`** | `0.4577` | `0.0023` |
| `nemo_image` | Image only | **`0.5119`** | `0.5090` | `0.0029` |
| `biology_text` | Unrelated text | **`0.1200`** | `0.1126` | `0.0074` |

  **Max abs diff vs official BF16 reference: `0.0074`** (`0 MiB` GPU VRAM).
- **Packed varlen text throughput (`0 MiB` GPU VRAM, `2.11–2.12 GB` RSS):**
  - `N=8` texts (`224` tok, `1` chunk): **`105.4 tok/s`** (`3.77 texts/s`, **`0.29` CPU cores**)
  - `N=24` texts (`686` tok, `2` chunks): **`140.8 tok/s`** (`4.93 texts/s`, **`0.38` CPU cores**)

## Contents

- [`nemotron35_embed_runner.py`](nemotron35_embed_runner.py) — Re-export of `shared/xdna2-deli-engine/npu_deli/nemotron35_embed_runner.py` (`Nemotron35EmbedNPURunner`, `Nemotron35Preprocessor`, `Nemotron35EmbedStats`).
- [`test_nemotron35_embed_npu.py`](test_nemotron35_embed_npu.py) — Live AMD XDNA2 per-shape parity, full multimodal parity + `DeliHookBus` audit, official NVIDIA NeMo multimodal retrieval benchmark, and packed varlen text throughput verifier.
- [`results/nemotron_35_embed_1b_npu_verification.json`](results/nemotron_35_embed_1b_npu_verification.json) — Live Strix Point XDNA2 verification JSON for `nvidia/Nemotron-3.5-Embed-1B-BF16`.

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "D:\bonsai-npu-models"

# Stream-convert Nemotron 3.5 Embed 1B (1.09 GB) or 8B directly from HuggingFace
python -m npu_deli.cli convert nemotron-3.5-embed-1b
python -m npu_deli.cli convert nemotron-3.5-embed-8b

# Embed text or multimodal (image + text) from CLI
python -m npu_deli.cli embed nemotron-3.5-embed-1b `
  --prefix "query:" `
  --text "What is NVIDIA NeMo Framework?"

python -m npu_deli.cli embed nemotron-3.5-embed-1b `
  --prefix "passage:" `
  --image "https://docs.nvidia.com/nemo-framework/user-guide/24.07/_images/nemo-llm-mm-stack.png" `
  --text "NeMo Framework offers comprehensive functionalities for developing both LLMs and Multimodal Models."

# Serve OpenAI-compatible POST /v1/embeddings (supports text and multimodal {"text":..., "image":...} objects, 0 MiB GPU VRAM)
python -u -m npu_deli.openai_server --model nemotron-3.5-embed-1b --mode fast --host 127.0.0.1 --port 18346

# Run full live XDNA2 multimodal verification & benchmark suite
python -u test_nemotron35_embed_npu.py --model-dir D:\bonsai-npu-models\nemotron-3.5-embed-1b-npu
```
