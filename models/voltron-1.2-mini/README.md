# Voltron 1.2 Mini: experimental XDNA2 projection runner

Status: development / hardware validation pending. This directory is additive; no changes to the existing runners or installed FastFlowLM catalog.

## Model and architecture

Use a local snapshot of [Akahsizrr/voltron-1.2-mini](https://huggingface.co/Akahsizrr/voltron-1.2-mini) at revision `431f1a60399517f28948114cc4e4655f73cda537`. The 22-file SHA-256 manifest is copied byte-for-byte from [VOLTRON-NATIVE-01](https://github.com/MoralityLabAI/LoopedTransformers/tree/f041c262724f68f00c3e27db8b622ddf2bf223a3/experiments/voltron_engram_native). Review the model's local custom code and applicable license before executing it. No weights, model code or vendor binaries are redistributed here.

The model has a 24-layer LFM3 backbone with hidden width 2048, gated short convolution, sliding and global attention, and six learned n-gram memory injections at layers 2, 6, 10, 14, 18 and 22. This first implementation uses the original CPU BF16 model and Engram lookup, with eligible linear projections redirected to the shared XDNA2 RTM2 Q4_K backend. Original parameters stay resident for reference comparisons and tied-weight safety. Convolution, attention, norms and memory remain host operations. Small or unsupported matrix shapes remain explicitly on CPU. This is a hybrid research runner, not an all-NPU LFM3 engine.

The upstream [FastFlowLM LFM3 benchmarks](https://fastflowlm.com/docs/benchmarks/lfm3_results/) establish native support for the base architecture. They are not Voltron benchmarks. A later optimized port should adapt FastFlowLM's LFM3 engine and preserve all six Engram injection points. A backbone-only GGUF or Q4NX conversion cannot be called the full Voltron 1.2 model.

## Local quickstart (Windows, from repository root)

Requirements: Python 3.11+, CPU-compatible PyTorch, numpy, safetensors, accelerate and transformers. Start with the prior native model's transformers 5.24.1 environment. The XDNA2 path needs the existing shared native DLL, AMD XRT/driver and RTM2 xclbin; see the shared engine setup. Use the existing local model snapshot; this runner never downloads anything.

```powershell
$R = "models/voltron-1.2-mini/runner.py"
$M = "D:/models/voltron-1.2-mini" # replace with your existing snapshot path
$env:CUDA_VISIBLE_DEVICES = ""
# Test and check every snapshot file before trusting local custom code.
python models/voltron-1.2-mini/test_runner.py
python $R verify --model-dir $M

# CPU reference, then first projection on XDNA2.
python $R cpu --model-dir $M --trust-local-code --tokens 8 --chunk 32 --out receipts/voltron-cpu.json
python $R parity --model-dir $M --trust-local-code --tokens 8 --chunk 32 --max-projections 1 --flm-dir "$env:NPU_DELI_FLM_DIR" --out receipts/voltron-one-projection.json

# All eligible decoder linear projections, then optional output head.
python $R parity --model-dir $M --trust-local-code --tokens 16 --scope layers --flm-dir "$env:NPU_DELI_FLM_DIR" --out receipts/voltron-layers.json
python $R parity --model-dir $M --trust-local-code --tokens 16 --scope all --flm-dir "$env:NPU_DELI_FLM_DIR" --out receipts/voltron-all.json
```

Set the actual FLM directory or use the existing backend defaults; supply `--bridge-dll` if needed. The optional `--pmode turbo` changes power mode; the default leaves it unchanged. Run serially with enough free system RAM, and preserve active GPU workloads. BF16 reference weights plus packed Q4_K weights and the memory tables coexist during this pilot. No live host RAM or discrete-GPU usage measurement has yet been made.

The `parity` mode pairs NPU and CPU logits under identical teacher-forced continuations and separately runs free greedy decoding. It also compares one-shot and chunked CPU prefill, explicitly passes `past_key_values` to avoid the previously observed cache keyword issue, resets Engram caches between runs, reports installed/skipped projections, and requires a positive native matrix-dispatch delta. It records model-load, packing, prefill and decode timing. Short B=1 prompts only for the first hardware run; no concurrency support. A failed dispatch raises rather than silently falling back.

## Test receipt

- Local CPU PyTorch 2.10.0+cpu: **5/5 contract tests passed**.
- Runner Git blob: `769492ff352932fbe621fddfe9063311e39964f9`.
- Test Git blob: `75f1356519933f32c6e50c0feecdf8e0d0864abc`.
- Snapshot manifest Git blob: `44c2b02f813869aece98a2b09bf0e9bd22a4db61`.
- Runner and test blobs were fetched back and matched the locally executed files.
- Tests cover projection chunking and BF16 bias/shape behavior, restoration of original forward methods, unsupported shapes, dispatch error propagation, cache-trace alignment and snapshot integrity rejection.
- These tests use synthetic CPU tensors and a fake RTM2 backend. They do not verify Q4_K numerics, real Voltron import, actual AMD driver behavior, or throughput. The environment lacked transformers, the Voltron weights and AMD NPU hardware. No repository-wide CI result is claimed.

## Native advancement protocol

1. Record XRT and driver version, NPU availability, free system RAM, process GPU memory before/after, and the pinned snapshot verification. Keep existing pretraining and all installed runners untouched.
2. Run the BF16 CPU reference, then one projection with the same prompt and forced continuation. Compare per-projection BF16/Q4_K results, validate bias and pad slicing, and retain every failure receipt. Require finite logits and actual XRT matrix dispatches. Compare chunked and full prefill and independently recomputed prefixes.
3. Scale to all eligible layers, then the optional output head. Run at least 32 varied short prompts and report paired top-1 agreement, KL, cosine, actual greedy divergence, task accuracy, host RAM, time and real NPU dispatches. Treat quantization differences as measurements, not exact-parity guarantees.
4. Port the previously tested per-row INT8 Engram memory path (approximately 2.98 GB saving in the separate CUDA experiment). Compare memory-enabled, disabled, permuted and quantized arms; verify identical hash addresses and incremental history. Preserve the six gates.
5. Optimize with the native FastFlowLM LFM3 family: inspect its exact version and conversion format, implement a host lookup / NPU injection boundary and validate all convolution and attention state transitions. No unverified modification of installed DLLs or model registry. Add OpenAI-compatible serving and batched rollouts only after single-stream correctness.
6. Record sustained tokens/s, prefill, p50/p95 latency, CPU usage, RSS, NPU dispatches, task accuracy and discrete GPU residency; compare against CPU and the RTX 5080. Published LFM3 results are contextual baselines only.

Keep receipts and code on the research branch. Keep local weights, paths containing personal information and secrets out of Git. Export verified data to DataGoblin only after the generation and verifier pipeline is independently checked.

Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM).


## VOLTRON-NPU-02: checked INT8 host memory and paired replay (2026-12-08)

The experimental `memory_int8.py` replaces the lookup table alone, preserving the original embedding forward, address calculation, boundary handling, and history update. Each replacement runs five native probes (short inputs, EOS/pad boundaries, batched lookup, cached continuation) and requires exact lookup-index and history agreement, finite outputs, and relative lookup RMSE <= 0.02. The replacement retains no original BF16 table or bound methods. It reports whether the original parameter was released. It uses INT8 rows and FP32 per-row scales, with conversion chunked to 4096 rows. For BF16 table row width d, raw storage changes from 2*d bytes to d+4 bytes per row; actual RAM savings depend on allocator and mmap behavior. This is a CPU inference-only compatibility shim. Its zero-element weight buffer supports upstream dtype/device queries, but direct weight indexing is intentionally unsupported. The real pinned model must pass the probes before this path can be accepted. On multi-layer conversion failure, discard the process; previously converted layers are not rolled back.

The new `matrix_bench.py` runs all four development arms with the same frozen procedural prompts (up to 32), using a single packed projection bridge for the two XDNA2 arms. It compares forced continuations against CPU BF16 and separately evaluates free greedy output. CPU reference cache validation independently recomputes uncached prefixes on the first root. Receipts include strict integer verification, capped generations, paired KL/top-1, complete token sequences, timing, process RSS and CPU time snapshots, conversion bytes, and native dispatch deltas per NPU arm. The process-level NVIDIA query is best effort; an empty process list under WDDM is not evidence of zero VRAM. Timings include Python instrumentation; arm order and warm-cache effects are not controlled. Only the small procedural roster is covered. Run additional task and long-context parity before enabling serving.

From the repository root:
```powershell
$M = "D:/models/voltron-1.2-mini"
$B = "models/voltron-1.2-mini/matrix_bench.py"
python -m unittest discover -s models/voltron-1.2-mini -p "test_*.py" -v
# CPU BF16 vs CPU INT8 smoke
python $B --model-dir $M --trust-local-code --roots 4 --tokens 8 --out receipts/voltron-npu02-cpu.json
# Four-arm smoke with one actual NPU projection
python $B --model-dir $M --trust-local-code --xdna2 --max-projections 1 --roots 4 --tokens 8 --out receipts/voltron-npu02-one.json
# All eligible decoder projections, then full 32-root development roster
python $B --model-dir $M --trust-local-code --xdna2 --max-projections 0 --scope layers --roots 32 --tokens 32 --out receipts/voltron-npu02-full.json
```
Supply the appropriate --flm-dir and --bridge-dll if backend defaults differ. Run each stage only after the prior one passes cache/lookup checks and the requested NPU arms record nonzero native dispatches. Report model and runtime revisions, XRT hardware receipts and actual memory use; do not publish private local paths. The full-roster run is still a development pilot. No automatic deployment gate is implied.

Eight new local CPU contract tests passed (see [test receipt](NPU02_TEST_RECEIPT.md)); all four new Python source blobs were verified against the locally tested files. Live Voltron import, full-model INT8 correctness, AMD hardware dispatch, native LFM3 integration, and OpenAI serving remain pending. The adapter has not been validated against the real upstream implementation in this container; the pinned model's custom-code URL was unavailable, and no local model snapshot or XRT device was present. The prior benchmark's reported memory saving is independent evidence and not a measurement of this new FP32-scale implementation.


## VOLTRON-NPU-03: local OpenAI-style teacher service (2026-12-08)

`serve.py` is an experimental, serial, loopback-only HTTP endpoint with `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions`. It accepts text messages, greedy single completions (`temperature=0`, `top_p=1`, `stream=false`), and bounded prompt/completion lengths. It explicitly resets model memory between requests, accounts for prompt and completion tokens, and fails closed after a generation/cache/native-dispatch failure. No prompt logging, streaming, tools, sampling, concurrent rollouts, authentication, or remote binding is provided. Do not expose this service to a network.

The XDNA2 mode requires a fresh full 32-root matrix receipt using all eligible decoder projections, at least 32 output tokens, the same chunk size, and matching source/model manifest and Python runtime fingerprint. Prior matrix receipts predate this fingerprint and must be replayed. The gate recomputes strict verifier counts from per-item responses and checks roster hashes, CPU full/chunked and uncached prefix parity (top-1 >= 99%, mean KL <= 0.001), a nonvacuous BF16 CPU baseline (>=16 solves), candidate loss of no more than two solves, candidate paired top-1 >= 90%, mean root KL <= 0.05, and a positive native dispatch delta. For INT8 it also requires successful native lookup probes in all six layers. These are provisional development thresholds for this narrow procedural roster; the receipt is local evidence, not signed hardware attestation. Source fingerprints do not bind the XRT driver, native DLL, xclbin or hardware serial. Record those separately and rerun qualification whenever the hardware/runtime changes. Long-context behavior and general task quality are unqualified; the service enforces a context cap, not a long-context correctness guarantee.

From repo root (PowerShell; substitute actual local model path and backend settings):
```powershell
$M = "D:/models/voltron-1.2-mini"
$R = "models/voltron-1.2-mini"
python -m unittest discover -s $R -p "test_*.py" -v
# Run the earlier one-projection smoke first, then produce a fresh qualification receipt.
python "$R/matrix_bench.py" --model-dir $M --trust-local-code --xdna2 --max-projections 0 --scope layers --roots 32 --tokens 32 --chunk 32 --out receipts/voltron-npu03-qualification.json
# Explicit CPU reference service (separate terminal; real model still needs validation).
python "$R/serve.py" --model-dir $M --trust-local-code --backend cpu --memory bf16 --port 18341
# Alternative: stop the CPU service, then launch the XDNA2 service if qualification passes.
python "$R/serve.py" --model-dir $M --trust-local-code --backend xdna2 --memory int8 --receipt receipts/voltron-npu03-qualification.json --port 18341 --chunk 32 --max-tokens 32
# Client test in another terminal.
Invoke-RestMethod http://127.0.0.1:18341/health
$body = @{model="voltron-1.2-mini"; messages=@(@{role="user";content="Return only the integer 7 times 8."}); temperature=0; max_tokens=16; stream=$false} | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:18341/v1/chat/completions -Method Post -ContentType application/json -Body $body
```
For the DataGoblin ensemble client, use the full URL `http://127.0.0.1:18341/v1/chat/completions` and model ID `voltron-1.2-mini`. Its greedy arm can be tested with a matching completion budget. The temperature-0.7 resample arm and any requests above the qualified output budget are unsupported and must remain excluded from this endpoint's evaluation until sampling and broader validation are implemented. No changes to DataGoblin or its training pipeline are made by this PR.

Seven new service tests and all eight prior extension tests passed locally (15 total in that directory). The HTTP contract was tested on a real loopback socket with a synthetic model. See [NPU03 test receipt](NPU03_TEST_RECEIPT.md). Full Voltron serving, hardware qualification, native LFM3 integration and teacher throughput are still pending.
