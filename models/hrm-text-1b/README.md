# Sapient HRM-Text-1B (`16L` L + `16L` H Hierarchical Reasoning Model) — AMD XDNA2 NPU Runner

Runs [`sapientinc/HRM-Text-1B`](https://huggingface.co/sapientinc/HRM-Text-1B) (`~1B`-parameter dual-timescale **Hierarchical Reasoning Model**: `16`-layer fast `L_module` + `16`-layer slow `H_module` iterating `H_cycles × (L_cycles + 1) = 2 × 4 → 128` logical layers via additive state injection `z_L + z_H`, `hidden_size = 1536`, `intermediate_size = 4096`, `12` MHA heads, `head_dim = 128`, sigmoid-gated attention `gqkv_proj`, parameterless Pre-RMSNorm + per-stack final RMSNorm, RoPE `theta = 10000`, `PrefixLM` bidirectional prompt masking, `vocab = 65536`) directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM**.

## Why HRM-Text-1B Fits XDNA2 Natively

Every single projection across all `32` physical layers (`16` L + `16` H) plus `lm_head` is **100% 512-aligned** (`0` padding on `mm_rtm2_glu.xclbin`):
- **Fused Gated QKV (`attn.gqkv_proj.weight`):** `[6144, 1536]` (`gate, q, k, v` in **1 single NPU dispatch per layer**!), followed by exact `sigmoid(gate) * attn_out` before `o_proj [1536, 1536]`.
- **Native on-NPU SwiGLU (`act_mode=3`):** `mlp.gate_up_proj.weight [8192, 1536]` is split during conversion into `gate_proj` + `up_proj` (`[4096, 1536]`) for **1 single fused SwiGLU NPU launch per layer**, followed by `down_proj [1536, 4096]`.
- **Exact PrefixLM Masking & Condition Tags:** Supports `token_type_ids == 1` bidirectional prompt prefill + causal completion, official condition tags (`direct`, `cot`, `noisy`, `synth`, composite `synth,cot`), elastic `(H_cycles, L_cycles)` test-time compute, `per_loop` / zero-blindness `last_loop` (`commit_kv`) KV caching, and full `DeliHookBus` hooks (`136/136` sites at `2×3`).

## Live Hardware Verification (Strix Point XDNA2, `0 MiB` Process GPU VRAM)

See [`results/hrm_text_1b_npu_verification.json`](results/hrm_text_1b_npu_verification.json):

- **Exact FP32 architectural parity vs `transformers.HrmTextForCausalLM`:**
  - PrefixLM bidirectional prefill (`H=2, L=3`): **`max_abs_err = 5.960e-08`**
  - KV-cached autoregressive decode (`pos=6, H=2, L=3`): **`max_abs_err = 2.980e-08`**
  - Pure causal prefill (`token_type_ids=0`): **`max_abs_err = 8.941e-08`**
- **Checkpoint conversion:** `2.37 GB` BF16 → **`0.78 GB`** on disk (`embed Q8_0 rel_l2 = 0.00536`, `mean Q4_1 rel_l2 = 0.07848`).
- **Load time:** **`2.52 s`** (all `32` physical layers + `lm_head` resident, `1.71–1.95 GB` RSS, **`0 MiB` GPU VRAM**).
- **Per-shape live XDNA2 (`mm_rtm2_glu`, `M=64`) vs CPU Q4_1 parity:**

| Projection | Shape `(M, K, N)` | NPU vs CPU Q4_1 Cosine | Latency (`M=64`) |
|---|---|---:|---:|
| `L_gqkv_fused` | `(64, 1536, 6144)` | **`0.999909`** | `1.72 ms` |
| `L_o_proj` | `(64, 1536, 1536)` | **`0.999940`** | `0.69 ms` |
| `L_swiglu_fused` (on-NPU SwiGLU) | `(64, 1536, 4096)` | **`0.999752`** | `1.85 ms` |
| `L_down_proj` | `(64, 4096, 1536)` | **`0.999945`** | `1.32 ms` |
| `H_gqkv_fused` | `(64, 1536, 6144)` | **`0.999911`** | `1.42 ms` |
| `H_swiglu_fused` (on-NPU SwiGLU) | `(64, 1536, 4096)` | **`0.999757`** | `1.37 ms` |
| `lm_head` | `(64, 1536, 65536)` | **`0.999885`** | `80.23 ms` |

- **Full `2 × 3` (`128` logical layers) PrefixLM NPU vs CPU Q4_1 parity:** **`logit_cos = 0.999817`**, exact `top1` match (`'The'`), **`0.87 s` NPU vs `59.58 s` CPU (`68.5×` speedup)**, **`DeliHookBus = 136/136` sites**.

### Elastic Dual-Timescale `(H, L)` Sweep (`synth,cot` — `"Explain why the sky is blue."`, `0 MiB` GPU VRAM)

| Cycles `(H, L)` | Logical Layers | Prefill TPS | Decode TPS | Host CPU | RSS | Output |
|---|---:|---:|---:|---:|---:|---|
| `H=1, L=1` | `32` | `43.6 tok/s` | **`3.79 tok/s`** | `1.10c` | `1.90 GB` | `"The answer to why tthe sky is blue involves several key steps..."` |
| `H=1, L=2` | `48` | `34.5 tok/s` | **`2.55 tok/s`** | `0.90c` | `1.91 GB` | `"The reason for the blue sky is that it contains more than just one_D"` |
| `H=2, L=2` | `96` | `19.0 tok/s` | **`1.52 tok/s`** | `0.67c` | `1.93 GB` | **`"The sky appears blue due to the scattering of sunlight by air molecu..."`** |
| **`H=2, L=3`** *(native)* | **`128`** | `13.0 tok/s` | **`1.24 tok/s`** | `0.71c` | `1.95 GB` | **`"The sky appears blue due to the scattering of sunlight by air molecu..."`** |

## Contents

- [`hrm_text_runner.py`](hrm_text_runner.py) — Re-export of `shared/xdna2-deli-engine/npu_deli/hrm_text_runner.py` (`HrmTextNPURunner`, `HrmTextGenStats`, `format_hrm_prompt`, `build_prefix_lm_mask`, `HRM_CONDITION_TOKENS`).
- [`test_hrm_text_npu.py`](test_hrm_text_npu.py) — Live AMD XDNA2 per-shape parity, full `128`-layer PrefixLM parity + `DeliHookBus` audit, and elastic `(H, L)` sweep.
- [`results/hrm_text_1b_npu_verification.json`](results/hrm_text_1b_npu_verification.json) — Live Strix Point XDNA2 verification JSON for `sapientinc/HRM-Text-1B`.

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "D:\bonsai-npu-models"

# Stream-convert sapientinc/HRM-Text-1B (2.37 GB BF16 -> 0.78 GB compact Q4_1/Q8_0)
python -m npu_deli.cli convert hrm-text-1b

# Generate on AMD XDNA2 NPU (supports --loops for H_cycles and --kv-mode per_loop/last_loop)
python -m npu_deli.cli generate hrm-text-1b --prompt "<|im_start|><|quad_end|><|object_ref_end|>Explain why the sky is blue.<|im_end|>" --loops 2 --max-tokens 64

# Serve OpenAI /v1/chat/completions (0 MiB GPU VRAM)
python -u -m npu_deli.openai_server --model hrm-text-1b --loops 2 --mode fast --host 127.0.0.1 --port 18349

# Run live XDNA2 parity + elastic (H, L) sweep
python -u test_hrm_text_npu.py --model-dir D:\bonsai-npu-models\hrm-text-1b-npu
```
