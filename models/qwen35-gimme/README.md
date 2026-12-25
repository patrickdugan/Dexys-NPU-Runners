# Qwen3.5-0.8B Gimme Recurrent Hybrid Runner (`Q0` / `Q1` / `Q2`) — AMD XDNA2 NPU

Native AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` discrete GPU VRAM, `< 1` host CPU core) runner for `Qwen/Qwen3.5-0.8B` and its `QWEN-GIMME-01` / `QWEN-GIMME-02` recurrent-depth checkpoints (`Q0`, `Q1`, `Q2`).

## Architecture Support

- **24 physical blocks** (18 GatedDeltaNet `linear_attention` + 6 `full_attention` with interleaved `(q, gate)` output gating and partial RoPE `factor=0.25`)
- **Zero-centered Qwen3.5 `(1 + weight)` RMSNorm** and `Qwen3_5RMSNormGated`
- **Visit-indexed hybrid cache (`Qwen35VisitCache`)**: independent rolling `conv_state` / `recurrent_state` and KV slots per logical visit (`24` visits for `Q0`, `44` visits for `Q1` flat and `Q2` nested)
- **Schedules:**
  - `Q0` (stock): `P4 A4 B4 M4 C8` (`24` visits: `18L + 6F`)
  - `Q1` (flat): `P4 A4^4 B4^2 M4^2 C8` (`44` visits: `33L + 11F`)
  - `Q2` (nested): `P4 ((A4)^2 B4 M4)^2 C8` (`44` visits: `33L + 11F`)
- **Quantized NPU footprint:** `744.1 MB` per checkpoint (`Q4_1` / `Q8_0` fused BOs: `[in_proj_qkv, in_proj_z]`, `[q_proj, k_proj, v_proj]`, SwiGLU `linear_glu`, streaming `lm_head_topk`)

## Verified Parity & Throughput (`results/*.json`)

| Checkpoint | Schedule | Visits | `cos(Q4 CPU vs XDNA2 NPU)` | `cos(Decode Cache)` | `lm_head_topk` Mismatches | Prefill (`tok/s`) | Decode (`tok/s`) | GPU VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base 0.8B (Q0)` | `P4 A4 B4 M4 C8` | 24 | `0.9986` | `0.99998` | `0` | `152.9` | `10.5` | `0 MiB` |
| `10M Q0` | `P4 A4 B4 M4 C8` | 24 | `0.9993` | `0.99998` | `0` | `149.1` | `10.2` | `0 MiB` |
| `60M Q1_ord` | `P4 A4^4 B4^2 M4^2 C8` | 44 | `0.9994` | `0.99997` | `0` | `101.6` | `6.5` | `0 MiB` |
| `60M Q2_ord` | `P4 ((A4)^2 B4 M4)^2 C8` | 44 | `0.9993` | `0.99995` | `0` | `100.5` | `6.2` | `0 MiB` |

## Usage

```powershell
# Convert a BF16 exported QWEN-GIMME checkpoint to Q4_1/Q8_0 XDNA2 NPU format
python -m npu_deli.converter --arch qwen35-gimme --src <bf16_ckpt_dir> --out <npu_dir> --tokenizer <tok_dir>

# Serve via OpenAI-compatible API (+ /tokenize endpoint for GoblinBench Research Verifiers v2.1)
python -u -m npu_deli.openai_server --model <npu_dir_name> --mode fast --port 18345
```
