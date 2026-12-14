# Theta (`200M` / `1B` / `3B`) — AMD XDNA2 NPU Runner

Runs [`weightspacelabs/theta-200M`](https://huggingface.co/weightspacelabs/theta-200M), [`weightspacelabs/theta-1B`](https://huggingface.co/weightspacelabs/theta-1B), and [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B) (conditional weight-space VAE foundation models from [`weightspacelabs/theta`](https://github.com/weightspacelabs/theta) that encode neural network `state_dict` weights into compact latent sequences and decode/edit them conditioned on layer-architecture embeddings **LAPE** and natural-language descriptions) directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM** and zero `diffusers`/CUDA dependencies.

Pairs natively with [`models/qwen3-embedding-8b/`](../qwen3-embedding-8b/) so **Qwen3-Embedding-8B** generates live 512-dim Matryoshka LAPE and description conditioning vectors on the same local AMD XDNA2 NPU (zero HuggingFace API token required).

## Why Theta Fits XDNA2 Natively

- **100% 512-aligned heavy projections across all three model scales:**
  - `theta-200m`: `d_model = 1024`, `8` enc + `8` dec layers (`n_head = 8`, `head_dim = 128`) → **`0.16 GB`** on disk (vs `0.86 GB` FP32)
  - `theta-1b`: `d_model = 1536`, `16` enc + `16` dec layers (`n_head = 12`, `head_dim = 128`) → **`0.66 GB`** on disk (vs `3.77 GB` FP32)
  - `theta-3b`: `d_model = 3072`, `14` enc + `14` dec layers (`n_head = 24`, `head_dim = 128`)
  - Every heavy transformer and embedding matrix (`c_attn`, `c_proj`, `mlp.c_fc`, `mlp.c_proj`, `position_embedding.mix`, `lape`) is natively divisible by `512` in both `N` and `K` (`0` padding on `mm_rtm2_glu.xclbin`).
- **Exact `M = 512` AIE2P tiling:** Each Theta weight window is `S = 2048 = 4 × 512` tokens (`256` scalar weights per token = `524,288` weights per window), saturating XDNA2's peak `M = 512` tile with zero wasted padding.
- **Exact FP32 compact layers:** Small IO/conditioning projections (`input_proj`, `output_proj`, `NormalGaussianSampler.fc_mean`, `ConditionEmbedder`, DiT `adaLN_modulation`, `LearnedNullSignals`, and norms — encoder `LayerNorm(eps=1e-5)` vs decoder affine-free `LayerNorm(eps=1e-6)`) stay exact FP32 in `scalars.pt`.
- **Self-contained weight-space pipeline:** Built-in `ThetaTokenizer` (`block_size=16`, `256` params/token, `window_size=2048`), `make_theta_windows` / `stitch_theta_windows`, `ThetaLAPEStore`, live `qwen_embedder` integration, and full `DeliHookBus` mechanistic interpretability hooks across encoder and decoder blocks.

## Live Hardware Verification (Strix Point XDNA2, `0 MiB` Process GPU VRAM)

See [`results/theta_200m_npu_verification.json`](results/theta_200m_npu_verification.json) and [`results/theta_1b_npu_verification.json`](results/theta_1b_npu_verification.json):

- **Exact FP32 architectural parity vs official `weightspacelabs/theta` `ThetaModel`:**
  - `encode` posterior mean: `max_abs_err = 2.38e-07`
  - `decode` (null conditioning): `max_abs_err = 4.77e-07`
  - `decode` (description conditioning): `max_abs_err = 4.77e-07`
- **Live AMD XDNA2 (`mm_rtm2_glu`, `pmode=turbo`, `0 MiB` GPU VRAM, paired with live `qwen3-embedding-8b-npu` LAPE & description embeddings):**

| Metric (2048-token window = `524,288` weights) | `theta-200m-npu` (`8+8` L, `D=1024`) | `theta-1b-npu` (`16+16` L, `D=1536`) |
|---|---:|---:|
| Disk footprint (Q4_1 + FP32 scalars vs FP32) | **`0.16 GB`** (vs `0.86 GB`) | **`0.66 GB`** (vs `3.77 GB`) |
| Load time / RSS / GPU VRAM | `0.47 s` · `0.93 GB` · **`0 MiB`** | `0.86 s` · `1.04 GB` · **`0 MiB`** |
| Per-shape NPU vs CPU Q4_1 cosine (`M=512`) | `0.999858 – 0.999901` (`1.08–3.76 ms`) | `0.999827 – 0.999979` (`0.82–4.68 ms`) |
| Live `qwen3-embedding-8b-npu` LAPE + desc | `6` keys (`stream_layers=True`): `29.5 tok/s` | `6` keys (resident): **`142.9 tok/s`** (`3.13 s` + `0.37 s`) |
| Encoder valid-tok latent cos (NPU vs CPU Q4_1) | **`0.999509`** | **`0.991257`** |
| Decoder weight cos (NPU vs CPU Q4_1) | **`0.999500`** | **`0.990579`** |
| Reconstructed weight cos vs original MLP | **`0.9770`** | **`0.9227`** |
| Reconstructed MLP functional output cosine | **`0.8358`** | **`0.8523`** |
| `DeliHookBus` audit | `17/17` sites | `33/33` sites |
| Full window speedup (NPU vs CPU Q4_1) | **`3.06×`** | **`4.17×`** |
| Fast-mode Encode (`2048` weight-toks) | **`2.81 s`** (**`727.8 tok/s`**, `136` NPU ops) | **`8.32 s`** (**`246.3 tok/s`**, `264` NPU ops) |
| Fast-mode Decode (`2048` weight-toks) | **`3.09 s`** (**`663.5 tok/s`**, `136` NPU ops) | **`8.85 s`** (**`231.4 tok/s`**, `264` NPU ops) |
| Host CPU usage during roundtrip | `0.90` cores | `0.96` cores |

## Contents

- [`theta_runner.py`](theta_runner.py) — Re-export of `shared/xdna2-deli-engine/npu_deli/theta_runner.py` (`ThetaNPURunner`, `ThetaTokenizer`, `ThetaLAPEStore`, `ThetaWindow`, `ThetaEncodedModel`, `ThetaDecodedModel`, `prepare_theta_lape`, `prepare_theta_description`, `make_theta_windows`, `stitch_theta_windows`).
- [`test_theta_npu.py`](test_theta_npu.py) — Live AMD XDNA2 NPU per-shape parity, live `Qwen3-Embedding-8B` LAPE/description integration, full 2048-token Encoder+Decoder parity + `DeliHookBus` audit, and functional MLP reconstruction verifier.
- [`results/theta_200m_npu_verification.json`](results/theta_200m_npu_verification.json) — Live Strix Point XDNA2 verification JSON for `weightspacelabs/theta-200M`.
- [`results/theta_1b_npu_verification.json`](results/theta_1b_npu_verification.json) — Live Strix Point XDNA2 verification JSON for `weightspacelabs/theta-1B`.

## Usage

```powershell
$env:PYTHONPATH = "..\..\shared\xdna2-deli-engine"
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_MODELS_DIR = "D:\bonsai-npu-models"

# Stream-convert Theta checkpoints directly from HuggingFace -> compact Q4_1 + FP32 scalars
python -m npu_deli.cli convert theta-200m
python -m npu_deli.cli convert theta-1b
python -m npu_deli.cli convert theta-3b

# Optional: also convert Qwen3-Embedding-8B for 100% local on-NPU LAPE & description embeddings
python -m npu_deli.cli convert qwen3-embed-8b

# Run full live XDNA2 verification (Theta + live Qwen3-Embedding-8B LAPE/description on NPU)
python -u test_theta_npu.py `
  --model-dir D:\bonsai-npu-models\theta-1b-npu `
  --qwen-embed-dir D:\bonsai-npu-models\qwen3-embedding-8b-npu
```

### Python API (Local Theta + Qwen3-Embedding-8B on XDNA2)

```python
import torch.nn as nn
from npu_deli.xdna2_backend import Xdna2DeliBackend
from npu_deli.qwen3_embed_runner import Qwen3EmbeddingNPURunner
from npu_deli.theta_runner import ThetaNPURunner

backend = Xdna2DeliBackend(lm_head_xclbin=None)
embedder = Qwen3EmbeddingNPURunner("D:/bonsai-npu-models/qwen3-embedding-8b-npu", backend=backend)
theta = ThetaNPURunner("D:/bonsai-npu-models/theta-1b-npu", backend=backend)

net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
encoded = theta.encode_model(net, qwen_embedder=embedder)
decoded = theta.decode_model(
    encoded,
    qwen_embedder=embedder,
    description="Compact two-layer MLP classifier.",
)
net.load_state_dict(decoded.state_dict, strict=True)
```
