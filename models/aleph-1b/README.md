# Data Goblin Aleph-A-1B (`14→24` Looped LM) — AMD XDNA2 NPU Runner

Runs **Data Goblin `Aleph-A-1B`** ([`MoralityLabAI/DataGoblin`](https://github.com/MoralityLabAI/DataGoblin), `999,352,320` unique parameters pretrained to `11.309B` tokens / `shard_104` via Prime-RL v0.12.0 hybrid Muon: `14` unique physical blocks executed across `24` logical depth steps via `schedule(r=2, s=1) = [0] + [1..10]*r + [11, 12]*s + [13]`, width `2048`, `16Q/4KV` GQA, `head_dim = 128`, interleaved complex RoPE `base = 10000`, pre-RMSNorm + final RMSNorm, shell `ff = 8192`, shared core `core_ff = 8960`, tied `49,152 × 2,048` SmolLM2 embed/`lm_head`) directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM**.

## Architecture & XDNA2 Execution Design

- **Range-ZIP v2 Checkpoint Converter (`aleph.direct-a.hybrid-muon.v2`):** Streams ONLY FP32 `weight` (`archive/data/0`) from the `128` PyTorch `.pt` shards via HTTP Range ZIP central directory parsing — skipping all FP32 AdamW/Muon optimizer moments (`m`, `v`) to cut download size by `>2×` and compress the `7.82 GiB` v2 checkpoint down to **`0.74 GB`** on disk (`Q4_1` hidden matrices + tied `lm_head` + `Q8_0` input embedding table + exact FP32 RMSNorms).
- **Fused QKV + Native on-NPU SwiGLU (`mm_rtm2_glu.xclbin`):**
  - Fused QKV BOs `[3072, 2048]` (`100%` 512-aligned, `1` NPU dispatch/block) across all `14` physical blocks.
  - Native on-NPU SwiGLU (`act_mode=3`, `1` NPU dispatch/block) for both shell (`8192`) and core (`8960`) blocks, with transparent `K`-padding (`8960 → 9216`) on core `down.weight`.
  - Tied `lm_head` `[49152, 2048]` (`100%` 512-aligned) on XDNA2.
- **Elastic Test-Time Depth (`--loops` / `core_passes`, `answer_passes`):** Supports arbitrary `(r, s)` recurrence schedules (`[0] + [1..10]*r + [11, 12]*s + [13]`), exact `per_loop` and zero-blindness `last_loop` (`commit_kv`) KV caching, and full `DeliHookBus` mechanistic interpretability hooks across every logical visit (`25/25` sites at `R=2, S=1`).

## Live Hardware Verification (`shard_104` / `11.309B` FINAL on Strix Point XDNA2, `0 MiB` GPU VRAM)

See [`results/aleph_a_1b_npu_verification.json`](results/aleph_a_1b_npu_verification.json):

- **Exact FP32 architectural parity vs official `DataGoblin` `Aleph` (`training/aleph_rlt_placement/gym.py`):**
  - Prefill (`R=2, S=1`, `24` blocks): **`max_abs_err = 0.000e+00`**
  - KV-cached decode (`pos=6, R=2, S=1`): **`max_abs_err = 7.153e-07`**
  - Elastic (`R=3, S=2`, `36` blocks): **`max_abs_err = 0.000e+00`**
- **Checkpoint conversion (`shard_104`, `step 43,144`):** `4.00 GB` FP32 weights (`7.82 GiB` v2 checkpoint) → **`0.74 GB`** on disk (`embed Q8_0 rel_l2 = 0.00723`, `mean Q4_1 rel_l2 = 0.07853`).
- **Load time:** **`3.15 s`** (`14` physical blocks resident, `1.59–1.72 GB` RSS, **`0 MiB` GPU VRAM**).
- **Per-shape live XDNA2 (`mm_rtm2_glu`, `M=64`) vs CPU Q4_1 parity:**

| Projection | Shape `(M, K, N)` | NPU vs CPU Q4_1 Cosine | Latency (`M=64`) |
|---|---|---:|---:|
| `qkv_fused` | `(64, 2048, 3072)` | **`0.999940`** | `2.86 ms` |
| `o_proj` | `(64, 2048, 2048)` | **`0.999941`** | `1.90 ms` |
| `shell_swiglu` (on-NPU SwiGLU) | `(64, 2048, 8192)` | **`0.999795`** | `9.29 ms` |
| `shell_down` | `(64, 8192, 2048)` | **`0.999946`** | `2.57 ms` |
| `core_swiglu` (on-NPU SwiGLU) | `(64, 2048, 8960)` | **`0.999799`** | `3.93 ms` |
| `core_down_pad` (`8960→9216`) | `(64, 8960, 2048)` | **`0.999945`** | `11.17 ms` |
| `lm_head_tied` | `(64, 2048, 49152)` | **`0.999832`** | `103.33 ms` |

- **Full `24`-block (`R=2, S=1`) live NPU vs CPU Q4_1 parity:** **`logit_cos = 0.999905`**, exact `top1` match (`' Paris'`), **`0.853 s` NPU vs `49.85 s` CPU (`58.4×` speedup)**, **`DeliHookBus = 25/25` sites**.

### Elastic Test-Time Depth Sweep (`0 MiB` GPU VRAM, `1.72 GB` RSS)

| Core Passes `R` (`S=1`) | Executed Blocks | Prefill TPS | Decode TPS (`32` tok) | Host CPU |
|---:|---:|---:|---:|---:|
| `R = 1` | `14` | `25.2 tok/s` | **`2.04 tok/s`** | `0.60c` |
| **`R = 2`** *(native)* | **`24`** | `16.8 tok/s` | **`2.11 tok/s`** | `0.73c` |
| `R = 3` | `34` | `28.9 tok/s` | **`1.39 tok/s`** | `0.48c` |
| `R = 4` | `44` | `7.7 tok/s` | **`0.56 tok/s`** | `0.23c` |

## Contents

- [`aleph_runner.py`](aleph_runner.py) — Re-export of `shared/xdna2-deli-engine/npu_deli/aleph_runner.py` (`AlephNPURunner`, `AlephGenStats`, `aleph_schedule`, `apply_aleph_rotary`).
- [`test_aleph_npu.py`](test_aleph_npu.py) — Live AMD XDNA2 per-shape parity, full `24`-block NPU vs CPU Q4_1 parity + `DeliHookBus` audit, and elastic `R=1..4` generation sweep.
- [`results/aleph_a_1b_npu_verification.json`](results/aleph_a_1b_npu_verification.json) — Live Strix Point XDNA2 verification JSON for `Aleph-A-1B` (`shard_104`).

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "D:\bonsai-npu-models"

# Stream-convert Aleph-A-1B v2 checkpoint (set HF_TOKEN / HF_TOKEN_FILE for private HF repos, or --local-dir for offline)
python -m npu_deli.cli convert aleph-1b

# Generate on AMD XDNA2 NPU with elastic core passes (--loops 1, 2, 3, 4)
python -m npu_deli.cli generate aleph-1b --prompt "The capital of France is" --loops 2 --max-tokens 32

# Serve OpenAI /v1/chat/completions for Goose (0 MiB GPU VRAM)
python -u -m npu_deli.openai_server --model aleph-1b --loops 2 --mode fast --host 127.0.0.1 --port 18348

# Run live XDNA2 parity + elastic depth sweep
python -u test_aleph_npu.py --model-dir D:\bonsai-npu-models\aleph-a-1b-npu
```
