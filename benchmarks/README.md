# Vanilla Inference Rollout TPS Benchmarks (AMD Ryzen AI XDNA2 NPU)

All benchmarks measured live on **AMD Strix Point XDNA2 (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM** (`pmode=performance` for FLM; `--mode fast` with 1 passive host CPU thread + C++ partial BO sync for custom architectures).

## Results Summary

| Model | Execution Path | Prefill tok/s | Decode tok/s | TTFT | CPU Cores | RSS RAM |
|---|---|---:|---:|---:|---:|---:|
| **`bonsai-2:2b`** | FLM fused `layer+attn` xclbin | `15.8` (21t) | **`10.63`** (64t) | `1.33s` | `0.45` | `1.94 GB` |
| **`bonsai-2:4b`** | FLM fused `layer+attn` xclbin | `9.4` (21t) | **`5.81`** (64t) | `2.23s` | `0.40` | `3.49 GB` |
| **`bonsai-2:9b`** | FLM fused `layer+attn` xclbin | `5.7` (21t) | **`3.46`** (64t) | `3.68s` | `0.28` | `7.57 GB` |
| **`nanbeige-4.2-3b (loops=1)`** | `xdna2_deli_npu` fast (`dequant+mm`) | **`28.8`** (256t) | `0.326` (8t) | `3.79s` | **`0.12`** | `4.92 GB` |
| **`nanbeige-4.2-3b (loops=2)`** | `xdna2_deli_npu` fast (`dequant+mm`) | `15.8` (256t) | `0.167` (8t) | `6.88s` | **`0.12`** | `4.96 GB` |
| **`dory-1.0-4b (loops=1)`** | `xdna2_deli_npu` fast (`dequant+mm`) | **`19.8`** (256t) | `0.235` (8t) | `5.15s` | **`0.16`** | `4.88 GB` |
| **`dory-1.0-4b (loops=2)`** | `xdna2_deli_npu` fast (`dequant+mm`) | `10.7` (256t) | `0.148` (8t) | `7.73s` | **`0.16`** | `4.88 GB` |
| **`inkling-2-mini (gguf-fast, p=3)`** | `gguf-fast` (`dequant+mm`, 48 MoE layers × 8 exp) | `0.15` (3t warm) | `0.051` (warm) | `20.41s` | `0.52` | `10.12 GB` |
| **`inkling-2-mini (gguf-fast, p=1)`** | `gguf-fast` (`dequant+mm`, 122 cold exp misses) | `0.27` (3t warm) | `0.032` | `10.97s` | `0.77` | `8.18 GB` |

*Notes:*
- `bonsai-2.5:27b-mtp` (`17.11 GB` Q4NX) was skipped during this run because only `9.94 GB` physical RAM was free alongside a pre-existing background `llama-server`.
- **Why fused FLM decode (`3.5–10.6 tok/s`) is ~20–30× faster than generic `dequant+mm` decode (`0.15–0.33 tok/s`):** FLM's model-specific `layer.xclbin` / `decode.xclbin` kernels implement native `M=1` Q4_1 GEMV, whereas shape-agnostic `mm.xclbin` hard-requires `M_pad=256` (wasting 255/256ths of compute on `M=1` decode while achieving `15–29 tok/s` when saturated on 256-token prefill/eval batches).
- For fast vanilla Inkling-2-Mini chat on NPU, use `models/inkling-2-mini/fast_npu.py --backend flm` (uses AMD-signed fused `Inkling-2-Mini-NPU2/{decode.xclbin, mm_rtm2_glu.xclbin, prefill_attn.xclbin}`).

Raw JSON: [`results/vanilla_npu_tps.json`](results/vanilla_npu_tps.json).
