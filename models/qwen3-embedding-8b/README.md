# Qwen3-Embedding-8B — AMD XDNA2 NPU Runner

Runs [`Qwen/Qwen3-Embedding-8B`](https://huggingface.co/Qwen/Qwen3-Embedding-8B) (36-layer Qwen3 dense bidirectional-to-last-token embedding encoder, `hidden_size=4096`, `intermediate_size=12288`, `32Q/8KV` GQA with per-head `q_norm`/`k_norm`, `head_dim=128`, `rope_theta=1e6`, `rms_norm_eps=1e-6`, last-token `<|endoftext|>` EOS pooling, and Matryoshka output truncation `32..4096`) directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM**.

Supports both **stream-converted compact `Q4_1`/`Q8_0` checkpoints** (`5.00 GB` vs `15.13 GB` BF16) and **direct `.gguf` files** (`Qwen3EmbeddingGGUFWeightStore`, zero repack step), plus **native Theta LAPE & description embedding helpers** (`embed_theta_lape()` / `embed_theta_description()`) so [`models/theta/`](../theta/) runs 100% locally on XDNA2 without any cloud API token.

## Why Qwen3-Embedding-8B Fits XDNA2 Natively

- **100% 512-aligned projections (zero padding on `mm_rtm2_glu.xclbin`):**
  - `qkv_fused`: `[6144, 4096]` (fused `q_proj + k_proj + v_proj` sibling BO)
  - `o_proj`: `[4096, 4096]`
  - `gate_proj + up_proj`: `[12288, 4096]` dispatched as **native on-NPU SwiGLU** (`act_mode=3`, zero host intermediate allocation)
  - `down_proj`: `[4096, 12288]`
  - No `lm_head` needed — saves `1.24 GB` of weights and compute vs causal Qwen3-8B.
- **Packed varlen batching (`M <= 512`):** Multiple short texts are concatenated tightly into a single `[1, M, 4096]` NPU pass with per-segment causal attention masks and exact RoPE positions (`0` wasted pad compute), saturating XDNA2's `64..512`-row tiles.
- **Chunked long-context KV cache (`>512` up to `32K` tokens):** Documents longer than `512` tokens stream through `512`-token causal chunks cleanly while keeping exact `<|endoftext|>` (`151643`) EOS last-token pooling.
- **Adaptive memory modes:**
  - **Resident zero-double-allocation mode (default when `>= 6 GB` RAM available):** Preloads fused QKV & SwiGLU XRT BOs directly (`6.31 s` load, `8.21–8.28 GB` RSS, `211–229 tok/s`).
  - **Low-RAM streaming mode (`stream_layers=True`):** Reuses a single set of scratch XRT BOs across all 36 layers (`~150 MB` NPU BO RAM — ideal when sharing RAM with Theta or other local models).

## Live Hardware Verification (Strix Point XDNA2, `0 MiB` Process GPU VRAM)

See [`results/qwen3_embed_8b_npu_verification.json`](results/qwen3_embed_8b_npu_verification.json):

- **Exact FP32 architectural parity vs `transformers.Qwen3Model`:** `max_abs_err = 9.69e-08` (packed varlen multi-text batch) and `5.96e-08` (chunked long-context KV path).
- **Checkpoint conversion:** `15.13 GB` BF16 → **`5.00 GB`** (`embed Q8_0 rel_l2 = 0.00536`, `mean Q4_1 rel_l2 = 0.07995`).
- **Load time:** **`6.31 s`** (all 36 resident fused layers, `pmode=turbo`, `0 MiB` GPU VRAM).
- **Per-shape live XDNA2 NPU (`mm_rtm2_glu`) vs CPU Q4_1 parity (`M=64`):**

| Projection | Shape `(M, K, N)` | NPU vs CPU Q4_1 Cosine | Latency (`M=64`) |
|---|---|---:|---:|
| `qkv_fused` | `(64, 4096, 6144)` | **`0.999910`** | `2.51 ms` |
| `o_proj` | `(64, 4096, 4096)` | **`0.999930`** | `1.41 ms` |
| `swiglu_fused` (on-NPU SwiGLU) | `(64, 4096, 12288)` | **`0.999771`** | `5.14 ms` |
| `down_proj` | `(64, 12288, 4096)` | **`0.999928`** | `3.29 ms` |

- **Full 36-layer live NPU vs CPU Q4_1 parity:** **`cos = 0.997739`**, **`0.333 s` NPU vs `72.295 s` CPU (`217.02×` speedup)**, `144` NPU dispatches, `DeliHookBus = 37/37` hook sites captured.
- **Official retrieval similarity benchmark (2 queries × 2 docs):**
  - Live XDNA2 Q4_1: `[[0.7377, 0.1212], [0.1081, 0.6362]]`
  - Official BF16 reference: `[[0.7493, 0.0751], [0.0880, 0.6318]]` (`max_abs_diff = 0.0461`)
- **Live Theta LAPE (`dim=512`, Matryoshka truncated & unit-norm):** `4` layer keys (`296` tok) in `1.45 s` (**`204.4 tok/s`**).
- **Packed varlen throughput (`0 MiB` GPU VRAM, `< 0.7` CPU cores, `8.21–8.27 GB` RSS):**
  - `N=8` texts (`176` tok, 1 packed chunk): **`210.72 tok/s`** (`9.58 texts/s`, `0.65` CPU cores)
  - `N=24` texts (`528` tok, 2 packed chunks): **`229.29 tok/s`** (`10.42 texts/s`, `0.69` CPU cores)

## Contents

- [`qwen3_embed_runner.py`](qwen3_embed_runner.py) — Re-export of `shared/xdna2-deli-engine/npu_deli/qwen3_embed_runner.py` (`Qwen3EmbeddingNPURunner`, `Qwen3EmbeddingTokenizer`, `Qwen3EmbedStats`, `Qwen3EmbeddingGGUFWeightStore`, `DEFAULT_RETRIEVAL_INSTRUCT`, `THETA_LAYER_PROMPT`, `format_qwen3_instruct`, `theta_layer_string`).
- [`test_qwen3_embed_npu.py`](test_qwen3_embed_npu.py) — Live AMD XDNA2 NPU parity, `DeliHookBus` audit, official retrieval similarity, Theta LAPE, and packed varlen throughput verifier.
- [`results/qwen3_embed_8b_npu_verification.json`](results/qwen3_embed_8b_npu_verification.json) — Live Strix Point XDNA2 verification and benchmark JSON.

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "D:\bonsai-npu-models"

# Stream-convert Qwen/Qwen3-Embedding-8B BF16 safetensors -> compact 5.00 GB Q4_1/Q8_0 checkpoint
python -m npu_deli.cli convert qwen3-embed-8b

# Embed texts from CLI (supports --instruct, Matryoshka --dim 32..4096, --stream-layers, or direct .gguf via --model-dir)
python -m npu_deli.cli embed qwen3-embed-8b `
  --instruct "Given a web search query, retrieve relevant passages that answer the query" `
  --text "What is the capital of China?" `
  --text "The capital of China is Beijing." `
  --dim 512

# Serve OpenAI-compatible POST /v1/embeddings on AMD XDNA2 (0 MiB GPU VRAM)
python -u -m npu_deli.openai_server --model qwen3-embed-8b --mode fast --host 127.0.0.1 --port 18345

# Run live XDNA2 verification & benchmark suite
python -u test_qwen3_embed_npu.py --model-dir D:\bonsai-npu-models\qwen3-embedding-8b-npu
```
