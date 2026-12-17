# Huginn-0125 (`3.5B` Looped Depth-Recurrent LM) — AMD XDNA2 NPU Runner

Runs [`tomg-group-umd/huginn-0125`](https://huggingface.co/tomg-group-umd/huginn-0125) (`3.5B`-parameter depth-recurrent **RecurrentGPT / RavenForCausalLM** with `2` prelude + `4×R` recurrent core + `2` coda `SandwichBlock` layers, elastic test-time compute `R = 1..64+`, default `R = 32` → `132` effective layers, `n_embd = 5280`, `55` MHA heads, `head_dim = 96`, `intermediate_size = 17920`, `adapter([x, e])` state injection, `qk_bias`, interleaved complex RoPE `base = 50000`, and `vocab = 65536`) directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM**.

## Architecture & XDNA2 Execution Design

- **Transparent `K`/`N` Zero-Padding (`DeliWeightStore`):** Huginn-0125's `n_embd = 5280` is not a multiple of `512` (`5280 = 10×512 + 160`). During stream-conversion, non-aligned dimensions are zero-padded once (`5280 → 5632/5376`, `10560 → 10752`, `15840 → 15872`) with `orig_shape` tracked in `manifest.json`; `DeliWeightStore` transparently zero-pads activations on `K` and slices outputs to `N_orig`, giving mathematically exact matmuls on `mm_rtm2_glu.xclbin`.
- **Native on-NPU Fused QKV & SwiGLU:**
  - `attn.Wqkv.weight` (`[15840→15872, 5280→5632]`) runs as a single fused QKV XRT BO per layer (`1` NPU dispatch).
  - `mlp.fc.weight` (`[35840, 5280]`) is split into `gate_proj` + `up_proj` (`[17920, 5280→5632]`, where `17920 = 35×512` is natively 512-aligned!) and dispatched as **native on-NPU SwiGLU** (`act_mode=3`, `1` NPU dispatch per layer).
- **Elastic Test-Time Compute (`--loops` / `n_loops`):** Run any recurrence depth `R` at inference time (`R = 1..64+`, default `32`) with either exact `per_loop` KV caching (matching `HuginnDynamicCache("full")`) or compact `last_loop` KV caching, plus full `DeliHookBus` mechanistic interpretability hooks across prelude, per-loop core, coda, and `final_norm` boundaries.

## Live Hardware Verification (Strix Point XDNA2, `0 MiB` Process GPU VRAM)

See [`results/huginn_0125_npu_verification.json`](results/huginn_0125_npu_verification.json):

- **Exact FP32 architectural parity vs official `tomg-group-umd/huginn-0125` `RavenForCausalLM`:**
  - Prefill (`R=3`, `16` executed blocks): **`max_abs_err = 0.000e+00`** (both latents & logits)
  - KV-cached autoregressive decode (`pos=6, R=3`): **`max_abs_err = 0.000e+00`**
- **Checkpoint conversion:** `15.65 GB` FP32 → **`2.73 GB`** on disk (`5.73×` smaller, `embed Q8_0 rel_l2 = 0.00530`, `mean Q4_1 rel_l2 = 0.07901`).
- **Load time:** **`9.40 s`** (all 8 physical blocks + adapter + `lm_head` resident, `pmode=turbo`, `0 MiB` GPU VRAM).
- **Per-shape live XDNA2 (`mm_rtm2_glu`, `M=64`) vs CPU Q4_1 parity:**

| Projection | Orig Shape `(M, K, N)` | NPU vs CPU Q4_1 Cosine | Latency (`M=64`) |
|---|---|---:|---:|
| `adapter` | `(64, 10560, 5280)` | **`0.999910`** | `10.23 ms` |
| `Wqkv_fused` | `(64, 5280, 15840)` | **`0.999876`** | `5.72 ms` |
| `attn_proj` | `(64, 5280, 5280)` | **`0.999911`** | `2.79 ms` |
| `swiglu_fused` (on-NPU SwiGLU) | `(64, 5280, 17920)` | **`0.999891`** | `16.00 ms` |
| `mlp_proj` | `(64, 17920, 5280)` | **`0.999917`** | `16.14 ms` |
| `lm_head` | `(64, 5280, 65536)` | **`0.999950`** | `364.31 ms` |

- **Full end-to-end `2 + 4×2 + 2` (`12` executed blocks) NPU vs CPU Q4_1 parity:** **`logit_cos = 0.999940`**, **`latent_cos = 0.999611`**, exact `top1` match (`' the'`), **`1.11 s` NPU vs `132.49 s` CPU (`119.6×` speedup)**, **`DeliHookBus = 13/13` sites**.

### Elastic Test-Time Recurrence Sweep (`0 MiB` GPU VRAM, `2.20–2.43 GB` RSS)

Prompt: `"What is the capital of France? Answer in one short sentence."`

| Recurrence `R` | Executed Blocks | Prefill TPS | Decode TPS | Host CPU | Output |
|---:|---:|---:|---:|---:|---|
| `R = 1` | `8` | `29.5 tok/s` | **`1.77 tok/s`** | `1.38c` | `"You are currently assigned as a teacher..."` (under-thought) |
| `R = 4` | `20` | `27.9 tok/s` | **`1.10 tok/s`** | `1.06c` | **`"The capital of France is Paris."`** |
| `R = 8` | `36` | `23.4 tok/s` | **`0.75 tok/s`** | `0.85c` | **`"The capital of France is Paris."`** |
| `R = 16` | `68` | `12.9 tok/s` | **`0.41 tok/s`** | `0.59c` | **`"Paris"`** |
| `R = 32` | `132` | `6.9 tok/s` | **`0.26 tok/s`** | `0.44c` | **`"Paris"`** |

## Contents

- [`huginn_runner.py`](huginn_runner.py) — Re-export of `shared/xdna2-deli-engine/npu_deli/huginn_runner.py` (`HuginnNPURunner`, `HuginnGenStats`, `format_huginn_chat`, `precompute_huginn_freqs_cis`, `apply_huginn_rotary`).
- [`test_huginn_npu.py`](test_huginn_npu.py) — Live AMD XDNA2 per-shape parity, full `12`-block NPU vs CPU Q4_1 parity + `DeliHookBus` audit, and elastic recurrence sweep (`R = 1, 4, 8, 16, 32`).
- [`results/huginn_0125_npu_verification.json`](results/huginn_0125_npu_verification.json) — Live Strix Point XDNA2 verification JSON for `tomg-group-umd/huginn-0125`.

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "D:\bonsai-npu-models"

# Stream-convert tomg-group-umd/huginn-0125 (15.65 GB FP32 -> 2.73 GB compact Q4_1/Q8_0)
python -m npu_deli.cli convert huginn

# Generate on AMD XDNA2 NPU with elastic test-time recurrence (--loops 4, 8, 16, 32, ...)
python -m npu_deli.cli generate huginn --prompt "The capital of France is" --loops 8 --max-tokens 32

# Serve OpenAI /v1/chat/completions for Goose (0 MiB GPU VRAM)
python -u -m npu_deli.openai_server --model huginn --loops 8 --mode fast --host 127.0.0.1 --port 18347

# Run full live XDNA2 parity + elastic recurrence sweep
python -u test_huginn_npu.py --model-dir D:\bonsai-npu-models\huginn-0125-npu
```
