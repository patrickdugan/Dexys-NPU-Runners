# Basil-1B & Basil-1B-TSD — AMD XDNA2 Deli-Sliced NPU Runner

Runs [`Rhine-AI/basil-1b`](https://huggingface.co/Rhine-AI/basil-1b) and [`Rhine-AI/basil-1b-tsd`](https://huggingface.co/Rhine-AI/basil-1b-tsd) (1B-parameter looped uniform-state block-diffusion DiT, `block_size=32`, 14 physical layers → 29 executed blocks via `2 prelude + 5×4 looped core + 7 coda`, `adaLN` timestep conditioning, `DiagonalWrite` prelude injection with `noise`-init recurrent state, and `LoopholeNorm` self-conditioning) directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM**.

## Why Basil-1B Fits XDNA2 Natively

Every heavy linear projection in Basil-1B (`attn_qkv [6144, 2048]`, `attn_out [2048, 2048]`, `mlp.0 [8192, 2048]`, `mlp.2 [2048, 8192]`, `loop_write.proj [2048, 2048]`, `output [65536, 2048]`) is natively 512-aligned in both `N` and `K` (`0` padding on `mm_rtm2_glu.xclbin`). Because each block-diffusion forward pass processes `M = B × 32` tokens (`32..384` rows across speculative branches), it directly fills XDNA2's `64..512`-row AIE2P tiles while committing multiple tokens per forward pass (`TPF = 2.67–5.33`).

Compact timestep conditioning layers (`sigma_map`, `adaLN_modulation`, norms, `mlp.{0,2}.bias`, `loophole_norm`, `loop_write.{gate,log_rate}`) remain exact BF16/FP32 in `scalars.pt` (`0.72 GB` total checkpoint on disk vs `2.00 GB` BF16).

## Live Hardware Verification (Strix Point XDNA2, `0 MiB` GPU VRAM)

See [`results/basil_npu_verification.json`](results/basil_npu_verification.json):

- **Exact FP32 architectural parity vs official [`Rhine-AI-Lab/basil`](https://github.com/Rhine-AI-Lab/basil) `DiTBackbone`:** `max_abs_err = 2.38e-06` (64-tok block-causal prefill) and `1.67e-06` (`out`) / `1.04e-07` (`latent`) / `2.38e-06` (`logits`) on `B=2` noisy block with loophole latent and distinct per-branch sigmas (`Q4_1+Q8_0` logit `cos = 0.9905`).
- **Per-shape live XDNA2 NPU (`mm_rtm2_glu`) vs CPU Q4_1 parity (`M=64`):** `cos = 0.999909 – 0.999945` across all 6 Basil-1B shapes (`attn_qkv` down to `1.78 ms`).
- **Full all-14-layer NPU vs CPU Q4_1 parity:** `logit_cos = 0.999704`, `latent_cos = 0.999755`, `top1 = 29/32`; `44.7×` faster than CPU Q4_1 (`352.9 ms` vs `15,788.9 ms`); full `29`-step (4-loop) NPU prefill = `391.7 ms`, `1`-block forward = `357.1 ms` (`119` NPU dispatches), `DeliHookBus` = `30/30` captures, streaming online-softmax entropy `max_abs_err = 0.000016` (`32/32` exact argmax).
- **Live generation (`Solve for x: 3x^2 - 7x + 2 = 0. Show your steps.`, `64` tokens, `0 MiB` GPU VRAM delta, `RSS = 1.77–2.00 GB`, `0.74–0.85` CPU cores):**
  - `stepwise` (`loops=4`): **`2.63 tok/s`** (`TPF = 0.97`, `66` fwds)
  - `lossless` (`loops=4`): `1.57 tok/s` (`TPF = 2.67`, `24` fwds, bit-identical output)
  - `prefix_eb` (`loops=4`): **`3.38 tok/s`** (`TPF = 3.37`, `19` fwds, bit-identical output)
  - `gated_of` (`loops=4`, `max_branches=8`): **`3.42–4.78 tok/s`** (`TPF = 5.33`, `12` fwds, bit-identical output)
  - `gated_of` (`loops=2` elastic, `max_branches=8`): **`4.02–6.65 tok/s`** (`TPF = 4.57–5.33`, `12–14` fwds, bit-identical output)

## Contents

- [`basil_runner.py`](basil_runner.py) — Standalone re-export of `shared/xdna2-deli-engine/npu_deli/basil_runner.py` (`BasilNPURunner`, `BasilChatTokenizer`, `BasilX0KVCache`, `BASIL_DECODE_PRESETS`).
- [`test_basil_npu.py`](test_basil_npu.py) — Live AMD XDNA2 NPU parity, `DeliHookBus` audit, and multi-mode TPS benchmark.
- [`results/basil_npu_verification.json`](results/basil_npu_verification.json) — Live Strix Point XDNA2 verification and benchmark JSON.

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "D:\bonsai-npu-models"

# Stream-convert Rhine-AI/basil-1b (or basil-tsd) directly into compact 0.72 GB Q4_1/Q8_0 checkpoint
python -m npu_deli.cli convert basil
# Optional TSD variant:
python -m npu_deli.cli convert basil-tsd

# Generate on AMD XDNA2 NPU (modes: stepwise, lossless, prefix_eb, gated_of, self_of, ancestral)
python -m npu_deli.cli generate basil --prompt "Solve for x: 3x^2 - 7x + 2 = 0." --basil-mode gated_of --loops 4 --max-tokens 128

# Serve OpenAI /v1/chat/completions (0 MiB GPU VRAM)
python -u -m npu_deli.openai_server --model basil --basil-mode gated_of --loops 4 --think --host 127.0.0.1 --port 18342

# Run full live XDNA2 parity + TPS verification suite
python -u test_basil_npu.py --model-dir D:\bonsai-npu-models\basil-1b-npu --max-tokens 64
```
