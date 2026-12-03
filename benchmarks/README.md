# Vanilla Inference Rollout TPS Benchmarks (AMD Ryzen AI XDNA2 NPU)

All benchmarks measured live on **AMD Strix Point XDNA2 (`aie2p`, 32 cores)** from system RAM with **0 MiB discrete GPU VRAM** (`pmode=turbo`).

## Before vs After Optimization

| Model | Before (`dequant+mm` / `performance`) | After (`mm_rtm2_glu` + fused BOs + `turbo`) | Speedup | Prefill tok/s (After) | TTFT (Before → After) | CPU Cores | RSS RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`bonsai-2:2b`** | `10.63` tok/s | **`28.48` tok/s** (64t) | **2.68×** | `37.9` (21t) | `1.33s → 0.55s` | `0.68` | `1.94 GB` |
| **`bonsai-2:4b`** | `5.81` tok/s | **`15.97` tok/s** (64t) | **2.75×** | `20.8` (21t) | `2.23s → 1.01s` | `0.59` | `3.49 GB` |
| **`bonsai-2:9b`** | `3.46` tok/s | **`9.49` tok/s** (64t) | **2.74×** | `14.0` (21t) | `3.68s → 1.50s` | `0.48` | `7.57 GB` |
| **`bonsai-2.5:27b-mtp`** | *(skipped — RAM)* | **`2.11` tok/s** (32t) | — | `6.9` (25t) | `3.62s` | `12.23` | `24.06 GB` |
| **`nanbeige-4.2-3b (loops=1)`** | `0.326` tok/s | **`6.881` tok/s** (32t) | **21.1×** | **`182.5`** (256t) | `3.79s → 0.24s` | **`0.36`** | `4.86 GB` |
| **`nanbeige-4.2-3b (loops=2)`** | `0.167` tok/s | **`3.757` tok/s** (32t) | **22.5×** | **`94.6`** (256t) | `6.88s → 0.47s` | **`0.37`** | `4.96 GB` |
| **`dory-1.0-4b (loops=1)`** | `0.235` tok/s | **`4.929` tok/s** (32t) | **21.0×** | **`113.1`** (256t) | `5.15s → 0.39s` | `0.55` | `4.82 GB` |
| **`dory-1.0-4b (loops=2)`** | `0.148` tok/s | **`2.911` tok/s** (32t) | **19.7×** | **`74.4`** (256t) | `7.73s → 0.85s` | `0.52` | `4.86 GB` |
| **`inkling-2-mini (gguf-fast, p=1)`** | `0.032` tok/s | **`0.257` tok/s** (8t) | **8.0×** | `1.06` (warm) | `10.97s → 4.70s` | `1.46` | `10.41 GB` |
| **`inkling-2-mini (gguf-fast, p=3)`** | `0.051` tok/s | **`0.174` tok/s** (8t) | **3.4×** | `0.57` (warm) | `20.41s → 8.78s` | `1.48` | `13.34 GB` |

## What Drove the 2.7×–22.5× Speedup

1. **Fused On-Chip Q4_K Dequant + BFP16 8×-MAC + Runtime-`M` (`mm_rtm2_glu.xclbin`):** Replaces the legacy 2-stage `dequant.xclbin + mm.xclbin` pipeline (which round-tripped 50 MB of BF16 weights through DDR and hard-padded `M=1` decode to `M_pad=256`). Uses 8×-MAC native BFP16 compute with runtime `m=16` (`64`-row dispatch instead of `256`) at **`cos = 0.9993–0.9999`** parity vs CPU reference.
2. **XDNA2 Turbo Clock Mode (`--pmode turbo` / `xrt-smi configure --pmode turbo`):** Lifts the Strix Point XDNA2 NPU out of `Default`/`Performance` clocks to `Turbo`, giving **~2.7×** across Bonsai 2B/4B/9B and stacking directly onto `mm_rtm2_glu`.
3. **Fused-N Weight BO Concatenation & Native On-NPU SwiGLU (`act_mode=3`):**
   - Concatenates sibling Q4_K BOs along `N` (exact `512`-row granularity, zero extra RAM in `fast_mode`): `q+k+v+g` (`4→1` XRT launch on Dory), `q+k+v` (`3→1` on Nanbeige), `gate+up` (`2→1` on Dory), `5`-way dense attention + `8`-expert decode concat on Inkling, and `32768`-row `lm_head` chunks (`16–21 → 4–6` launches).
   - Interleaves `[up_32, gate_32]` Q4_K tiles for Nanbeige to run **fused on-NPU SwiGLU** (`silu(gate) * up` inside AIE cores, `cos = 0.999999`, half output DMA sync).
4. **Zero-Copy Host Glue & Multi-Threaded Native C++ Packers:**
   - Precomputed per-layer FP32 scales & RoPE tables, pre-allocated chunked FP32 KV caches, and zero-copy GQA reshape cut Dory/Nanbeige host overhead from `~200 ms/tok` to `<40 ms/tok`.
   - Multi-threaded C++ `xdna2_convert_q4_1_reordered_to_q4k` cuts Dory/Nanbeige startup from `~26s` to **`2.7–4.1s`**.
   - Direct multi-threaded C++ `xdna2_pack_ggml_to_q4k` (NVFP4/Q8_0/Q5_K/Q4_K → FLM Q4_K with zero 21 MB FP32 intermediates) + plain-RAM LRU / reusable XRT scratch BO pool cuts Inkling cold expert packing from `119 ms → 6–11 ms` and cold 5-token prefill from `>900s → 21s`.

*Note:* For maximum-speed vanilla Inkling-2-Mini chat on NPU (no custom GGUF streaming), use `models/inkling-2-mini/fast_npu.py --backend flm` (AMD-signed fused `Inkling-2-Mini-NPU2` xclbins).

## High-Throughput Batched Parallel Rollouts (`B = 1..512`, `0 MiB` GPU VRAM)

Because `mm_rtm2_glu.xclbin` executes `64..512`-row AIE2P tiles (`m=16..128`), batching parallel trajectories, BPD sweeps, or variable-length prompts fills the free AIE compute lanes. Paired with native C++ AVX2 fused `RoPE + KV-cache + GQA` (`xdna2_fused_gqa_decode`), fused RMSNorm/L2Norm/Dory nGPT ops, and zero-allocation streaming BF16 `lm_head` top-k (including per-vocab `logit_scale_vec`), both models scale cleanly past **100–300+ tok/s** on the laptop NPU alone (leaving your discrete GPU 100% free):

| Model | `B=1` Solo Peak | `B=64` (`m=16`) | `B=128` (`m=32`) | `B=256` (`m=64`) | `B=512` (`m=128` zero-rearm) | Gain vs `B=1` | Gain vs Original `dequant+mm` | Variable-Length `B=4` vs `B=1` Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`nanbeige-4.2-3b (loops=1)`** | `6.88` tok/s | `154.3` tok/s | `215.9` tok/s | `168.0` tok/s | **`305.9` tok/s** (`2.50`c, `10.3 GB`) | **44.5×** | **938×** | `3/4` seq (`41/48` tok) |
| **`nanbeige-4.2-3b (loops=2)`** | `3.76` tok/s | `67.7` tok/s | `78.2` tok/s | `90.6` tok/s | **`94.8` tok/s** (`2.92`c, `15.8 GB`) | **25.2×** | **568×** | `3/4` seq (`41/48` tok) |
| **`dory-1.0-4b (loops=1)`** | `4.93` tok/s | `107.0` tok/s | `130.7` tok/s | `141.3` tok/s | **`162.2` tok/s** (`2.86`c, `10.8 GB`) | **32.9×** | **690×** | **`4/4` seq (`48/48` tok exact)** |
| **`dory-1.0-4b (loops=2)`** | `2.91` tok/s | `66.6` tok/s | `86.5` tok/s | `86.7` tok/s | **`116.9` tok/s** (`3.17`c, `10.4 GB`) | **40.2×** | **790×** | **`4/4` seq (`48/48` tok exact)** |

*Tip:* `B=1..512` numbers above were measured even while Windows `WorkloadsSessionHost` held 2 active background NPU contexts (check with `xrt-smi examine -r aie-partitions`). Pausing Windows Studio Effects / AI background NPU workloads yields further headroom.

CLI usage:
```bash
python shared/xdna2-deli-engine/batch_rollout_npu.py \
  --model dory --model-dir /path/to/dory-1.0-4b-npu \
  --prompt "Explain how a bicycle stays upright." --batch 128 --loops 2 --tokens 64
```

Raw JSONs: [`results/vanilla_npu_tps.json`](results/vanilla_npu_tps.json) · [`results/batched_npu_tps.json`](results/batched_npu_tps.json).
