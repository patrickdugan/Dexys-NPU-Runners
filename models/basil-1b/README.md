# Basil-1B & Basil-1B-TSD — AMD XDNA2 DUO Block-Diffusion NPU Runner (`DuoDiT`)

Runs [`Rhine-AI/basil-1b`](https://huggingface.co/Rhine-AI/basil-1b) and [`Rhine-AI/basil-1b-tsd`](https://huggingface.co/Rhine-AI/basil-1b-tsd) (1B-parameter looped uniform-state **DUO** block-diffusion **DuoDiT**, `block_size=32`, 14 physical layers → 29 executed blocks via `2 prelude + 5×4 looped core + 7 coda`, compact & per-token `adaLN` timestep conditioning, `DiagonalWrite` prelude injection with `noise`-init recurrent state, and `LoopholeNorm` self-conditioning) directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM**.

Implements the **complete official [`Rhine-AI-Lab/basil`](https://github.com/Rhine-AI-Lab/basil) DUO inference suite** on XDNA2:
- **Single-stream speculative & order-free DUO samplers:** `stepwise`, `lossless` (Mix-Order SSD), `prefix_eb`, `prefix_eb_t030`, `gated_of`, `gated_of_nofree`, `gated_of_strict`, `self_of`
- **Provably lossless Commutative Recombining Order-DAG + Top-2 Token-Tree:** `dag_order`, `dag_tree` (powered by chunked streaming `lm_head_top2_entropy`)
- **Rolling Entropy Sampling (RES, `arXiv:2611.29066`) & Unified EB:** `res` (per-token `[B, S]` sigma conditioning + simultaneous prefix KV encode + sliding window)
- **Official DUO uniform-state posterior sampler:** `ancestral` ($q(x_s \mid x_t, x_0)$ with FP64 posterior + Gumbel-max)
- **Continuous-batching variable-KV-len DUO engine (`generate_batched`, `bs=1..64`):** `stepwise`, `eb_t015`, `eb_t030`, `eb_t050` with BF16 per-slot KV cache and immediate EOS slot refill

## Why Basil-1B DUO Fits XDNA2 Natively

Every heavy linear projection in Basil-1B (`attn_qkv [6144, 2048]`, `attn_out [2048, 2048]`, `mlp.0 [8192, 2048]`, `mlp.2 [2048, 8192]`, `loop_write.proj [2048, 2048]`, `output [65536, 2048]`) is natively 512-aligned in both `N` and `K` (`0` padding on `mm_rtm2_glu.xclbin`). Because each DUO block-diffusion pass processes `M = B × 32` tokens (`32..512` rows across speculative branches or continuous-batching slots), it saturates XDNA2's `64..512`-row AIE2P tiles natively (`bs=16 → M=512`, exact tile peak) while committing multiple tokens per forward pass (`TPF = 2.67–5.33` single-stream, **`48.76`** at `bs=16`).

Compact timestep conditioning layers (`sigma_map`, `adaLN_modulation`, norms, `mlp.{0,2}.bias`, `loophole_norm`, `loop_write.{gate,log_rate}`) remain exact BF16/FP32 in `scalars.pt` (`0.72 GB` total checkpoint on disk vs `2.00 GB` BF16).

## Live Hardware Verification (Strix Point XDNA2, `0 MiB` Process GPU VRAM)

See [`results/basil_npu_verification.json`](results/basil_npu_verification.json) (`Rhine-AI/basil-1b`) and [`results/basil_tsd_npu_verification.json`](results/basil_tsd_npu_verification.json) (`Rhine-AI/basil-1b-tsd`):

- **Exact FP32 architectural parity vs official [`Rhine-AI-Lab/basil`](https://github.com/Rhine-AI-Lab/basil) `DiTBackbone`:** `max_abs_err = 2.38e-06` (64-tok block-causal prefill) and `1.67e-06` (`out`) / `1.04e-07` (`latent`) / `2.38e-06` (`logits`) on `B=2` noisy block with loophole latent and distinct per-branch sigmas (`Q4_1+Q8_0` logit `cos = 0.9905`).
- **Per-shape live XDNA2 NPU (`mm_rtm2_glu`) vs CPU Q4_1 parity (`M=64`):** `cos = 0.999909 – 0.999945` across all 6 Basil-1B shapes (`attn_out = 0.70–0.81 ms`, `attn_qkv = 1.43–1.61 ms`, `lm_head = 7.92–8.21 ms`).
- **Full all-14-layer NPU vs CPU Q4_1 parity:** `logit_cos = 0.999704`, `latent_cos = 0.999755`, `top1 = 29/32`; `58.1×` faster than CPU Q4_1 (`112.9 ms` vs `6,558.8 ms` for 1-loop prefill); full `29`-step (4-loop) NPU prefill = **`217.8 ms`**, `1`-block forward = **`255.8 ms`** (`119` NPU dispatches), `DeliHookBus` = `30/30` captures, streaming online-softmax `ent_err = 0.000016` and `top2_p2_err = 0.000004` (`32/32` exact top-1 & top-2).

### Live DUO Generation Throughput (`64` tokens/req, `0 MiB` Process GPU VRAM, `< 0.93` CPU cores, `1.08–2.29 GB` RSS)

| Mode / Path | Loops | `basil-1b` Decode / Steady TPS (`TPF`) | `basil-1b-tsd` Decode / Steady TPS (`TPF`) | Notes |
|---|---:|---|---|---|
| **`res`** (Rolling Entropy Sampling) | `4` | **`7.39 tok/s`** (`TPF = 3.37`, `19` fwds) | **`7.93 tok/s`** (`TPF = 3.56`, `18` fwds) | **Fastest full-depth single-stream DUO mode** (`1.08–1.68 GB` RSS) |
| **`gated_of`** (elastic `loops=2`) | `2` | **`8.32 tok/s`** (`TPF = 4.57`, `14` fwds) | **`10.27 tok/s`** (`TPF = 4.92`, `13` fwds) | Elastic half-loop depth, bit-identical math reasoning |
| **`gated_of`** (`max_branches=8`) | `4` | **`3.38–5.05 tok/s`** (`TPF = 5.33`, `12` fwds) | **`5.47 tok/s`** (`TPF = 4.57`, `14` fwds) | Gated order-free + free commits |
| **`prefix_eb`** | `4` | **`3.34–3.38 tok/s`** (`TPF = 3.56`, `18` fwds) | **`4.96 tok/s`** (`TPF = 3.56`, `18` fwds) | Peak-accuracy TSD BF16 preset |
| **`dag_order`** (provably lossless) | `4` | **`2.13 tok/s`** (`TPF = 3.05`, `21` fwds) | **`2.13 tok/s`** (`TPF = 2.56`, `25` fwds) | Commutative Recombining Order-DAG (`+14%` TPF vs `lossless`) |
| **`dag_tree`** (provably lossless) | `4` | **`1.78 tok/s`** (`TPF = 2.78`, `23` fwds) | — | Order-DAG + Top-2 Token-Tree (`lm_head_top2_entropy`) |
| **`stepwise`** (`commit_k=1`) | `4` | **`3.83 tok/s`** (`TPF = 0.97`, `66` fwds) | — | Reference 1-token-per-pass baseline |
| **`ancestral`** (DUO uniform posterior) | `4` | **`2.45 tok/s`** (`TPF = 0.97`, `66` fwds) | — | Official DUO $q(x_s \mid x_t, x_0)$ posterior |
| **Batched DUO `bs=4`** (`eb_t030`) | `4` | **`13.29`** sys / **`13.84 tok/s`** steady (`TPF = 12.19`) | — | `3.46 tok/s/req`, `1.14 GB` RSS |
| **Batched DUO `bs=8`** (`eb_t030`) | `4` | **`13.89`** sys / **`15.04 tok/s`** steady (`TPF = 23.27`) | **`15.46`** sys / **`16.43 tok/s`** steady (`TPF = 25.60`) | `1.88–2.05 tok/s/req`, `1.32–1.89 GB` RSS |
| **Batched DUO `bs=16`** (`eb_t030`) | `4` | **`20.08`** sys / **`21.07 tok/s`** steady (`TPF = 48.76`) | **`16.35`** sys / **`17.90 tok/s`** steady (`TPF = 48.76`) | `M = 512` exact XDNA2 tile peak, `1.70–2.29 GB` RSS |

## Contents

- [`basil_runner.py`](basil_runner.py) — Standalone re-export of `shared/xdna2-deli-engine/npu_deli/basil_runner.py` (`BasilNPURunner` / `BasilDuoNPURunner`, `BasilChatTokenizer`, `BasilX0KVCache`, `BasilBatchedKVCache`, `BASIL_DECODE_PRESETS`, `BASIL_DAG_PRESETS`, `BASIL_BATCHED_MODES`, `eb_accept_mask`).
- [`test_basil_npu.py`](test_basil_npu.py) — Live AMD XDNA2 NPU parity (`top1`, `top2`, `DeliHookBus`), single-stream DUO modes, and continuous-batching TPS verifier.
- [`results/basil_npu_verification.json`](results/basil_npu_verification.json) — Live Strix Point XDNA2 verification and benchmark JSON for `Rhine-AI/basil-1b`.
- [`results/basil_tsd_npu_verification.json`](results/basil_tsd_npu_verification.json) — Live Strix Point XDNA2 verification and benchmark JSON for `Rhine-AI/basil-1b-tsd`.

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "D:\bonsai-npu-models"

# Stream-convert Rhine-AI/basil-1b and Rhine-AI/basil-1b-tsd into compact 0.72 GB Q4_1/Q8_0 checkpoints
python -m npu_deli.cli convert basil
python -m npu_deli.cli convert basil-tsd

# Generate on AMD XDNA2 NPU (all DUO modes: stepwise, lossless, dag_order, dag_tree, prefix_eb, gated_of, self_of, res, ancestral)
python -m npu_deli.cli generate basil --prompt "Solve for x: 3x^2 - 7x + 2 = 0." --basil-mode res --loops 4 --max-tokens 128
python -m npu_deli.cli generate basil --prompt "Solve for x: 3x^2 - 7x + 2 = 0." --basil-mode dag_order --loops 4 --max-tokens 128
python -m npu_deli.cli generate basil-tsd --prompt "Solve for x: 3x^2 - 7x + 2 = 0." --basil-mode gated_of --loops 2 --max-tokens 128

# Continuous batched DUO rollouts (bs=1..64; 20-21 tok/s at bs=16, 0 MiB GPU VRAM)
python ..\..\shared\xdna2-deli-engine\batch_rollout_npu.py --model basil --model-dir D:\bonsai-npu-models\basil-1b-npu --batch 16 --basil-batched-mode eb_t030 --tokens 64

# Serve OpenAI /v1/chat/completions (0 MiB GPU VRAM)
python -u -m npu_deli.openai_server --model basil --basil-mode res --loops 4 --think --host 127.0.0.1 --port 18342

# Run full live XDNA2 parity + DUO TPS verification suite
python -u test_basil_npu.py --model-dir D:\bonsai-npu-models\basil-1b-npu --max-tokens 64
```
