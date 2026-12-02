# Inkling-2-Mini ("Inky Mini") — AMD XDNA2 Deli-Sliced NPU Adapter

Runs [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`inkling2_loop`, **26.2B total / 128×1.8B MoE, 8 active experts, 24 physical → 48 effective layers via 3-pass looped core**) directly on the **AMD Ryzen AI XDNA2 NPU (`aie2p`, 32 cores)** from a memory-mapped GGUF with **0 MiB discrete GPU VRAM**.

## What's Implemented
- **[`gguf_inkling.py`](gguf_inkling.py)** — Zero-copy `mmap` GGUF v3 reader with exact vectorized dequantizers for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`, and `NVFP4` (exact UE4M3 scales + E2M1 LUT + per-expert `.scale`), plus single-expert slicing so all 128 experts never need to be materialized at once.
- **[`inkling_npu_store.py`](inkling_npu_store.py)** — Auto-pads `K` (`2304 → 2560`, `1152 → 1536`, `3072 → 3072`) and `N` (`% 128 == 0`) to AIE2P `dequant.xclbin + mm.xclbin` alignment, keeps all 144 dense attention projections resident in XRT Q4_1 BOs (~550 MB), and manages a bounded LRU XRT Q4_1 BO cache for active MoE experts.
- **[`inkling2_runner.py`](inkling2_runner.py)** — Full mathematically exact `inkling2_loop` forward pass:
  - 6-layer prelude (`0..5`) + 12-layer looped core (`6..17` × `n_passes`, elastic `1..3`) + 6-layer coda (`18..23`)
  - Block Attention Residuals (`attn_res_block_size = 6`)
  - Cross-pass `loop_msg_query` bank mixing + low-rank (`rank=64`) `gain`/`forget` loop controllers
  - Hybrid SWA (1024) + Global Attention with causal ShortConv (`l_cache=4`), dynamic global K/V conv taps, L2 Q/K/Rel clipping, relative-position attention bias, zero-sink softmax, and gated output
  - 128-expert Top-8 Sigmoid+bias MoE (`route_scale=8.0`) with **SiTU** activation (`beta=4.0`, `linear_beta=25.0`) + `ffn_post_conv`
  - Final logit softcapping (`30.0 * tanh(x / 30.0)`) + unpadded vocab slice (`200058`)
  - ANE-inspired `DeliHookBus` hooks at every slice + reusable 6-layer `InklingPreludeCheckpoint` (`run_prelude()` / `forward_from_prelude()`).
- **[`test_inkling_npu.py`](test_inkling_npu.py)** — End-to-end live AMD XDNA2 NPU parity, `llama.cpp` cross-check, elastic loop replay, and hook capture verification.

## Live Hardware Verification (`Inkling-2-Mini-UD-Q4_K_M.gguf`, Strix Point XDNA2)
Verified against official `llama.cpp` (`inkling2_loop`) on `"The capital of France is"` (see [`results/inkling_npu_verification.json`](results/inkling_npu_verification.json)):

- **Per-shape NPU vs GGUF FP32 parity (10 dense `Q8_0` + MoE `NVFP4`/`Q5_K`/`Q8_0` shapes):** `cos = 0.9966 – 0.9973`
- **Exact GGUF FP32 architecture parity vs `llama.cpp`:** **5 / 5 exact top-5 token IDs in identical rank order** (`152717 ' Paris'`, `167815 ' ________'`, `149881 ' in'`, `149876 ' the'`, `145038 '...'`)
- **Full 48-layer live AMD XDNA2 NPU logit cosine vs FP32 ref:** **`0.997505`** (`0 MiB` GPU VRAM, `11,064` total NPU kernel dispatches across cold + warm runs, `48/48` `resid_post` deli-hook captures)
- **Live NPU top-1 prediction:** **`' Paris'` (`152717`)** at both full `passes=3` (`22.50s` warm replay from prelude) and elastic `passes=1` (`19.29s` warm replay from prelude).

## Non-Mechinterp Pure RAM + NPU Fast Mode ([`fast_npu.py`](fast_npu.py))

```powershell
# Option A: 100% fused AMD-signed Inkling-2-Mini-NPU2 xclbins via FastFlowLM (~1-3% CPU, 0 MiB GPU VRAM)
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
python fast_npu.py --backend flm --serve --port 52625

# Option B: Direct local GGUF low-CPU non-mechinterp mode (1 passive CPU thread, fused 5-way NPU QKV/Rel/Gate, optional disk Q4_1 cache)
$env:NPU_DELI_BRIDGE_DLL = "..\..\shared\xdna2-deli-engine\native\build\xdna2_deli_npu.dll"
python fast_npu.py --backend gguf-fast --gguf "C:\path\to\Inkling-2-Mini-UD-Q4_K_M.gguf" --cache-dir .\q41_cache
```

## Mechinterp / Verification Usage

```powershell
$env:NPU_DELI_FLM_DIR = "C:\path\to\flm\extracted"
$env:NPU_DELI_BRIDGE_DLL = "..\..\shared\xdna2-deli-engine\native\build\xdna2_deli_npu.dll"

python -u test_inkling_npu.py `
  --gguf "C:\path\to\Inkling-2-Mini-UD-Q4_K_M.gguf" `
  --prompt "The capital of France is" `
  --passes 3 `
  --max-cached-experts 1536
```
