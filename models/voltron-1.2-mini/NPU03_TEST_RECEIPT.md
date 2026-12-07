# VOLTRON-NPU-03: local teacher service test receipt

Scope: CPU contract tests only, PyTorch 2.10.0+cpu. No real Voltron weights, transformers installation, AMD XRT device or driver were available in this execution environment. The HTTP test used a real loopback socket and a synthetic tokenizer/model. The readiness fixture is synthetic, not a hardware qualification receipt.

Command from the model directory:

```sh
python -m py_compile serve.py matrix_bench.py
python -m unittest discover -v -p 'test_*.py'
```

Executed suite (the previous five runner tests were not in this local extension directory and are not counted here):

```text
test_independent_uncached_prefixes (test_matrix_bench.Tests.test_independent_uncached_prefixes) ... ok
test_matched_prefix_and_greedy (test_matrix_bench.Tests.test_matched_prefix_and_greedy) ... ok
test_roster_stable_and_strict (test_matrix_bench.Tests.test_roster_stable_and_strict) ... ok
test_direct_weight_unsupported (test_memory_int8.Tests.test_direct_weight_unsupported) ... ok
test_mismatch_rolls_back (test_memory_int8.Tests.test_mismatch_rolls_back) ... ok
test_native_hash_history_and_release (test_memory_int8.Tests.test_native_hash_history_and_release) ... ok
test_nonfinite_and_multilayer (test_memory_int8.Tests.test_nonfinite_and_multilayer) ... ok
test_row_error_tiny_zero_and_storage (test_memory_int8.Tests.test_row_error_tiny_zero_and_storage) ... ok
test_engine_cache_and_reset (test_serve.Tests.test_engine_cache_and_reset) ... ok
test_fail_closed (test_serve.Tests.test_fail_closed) ... ok
test_gate_mutations (test_serve.Tests.test_gate_mutations) ... ok
test_gate_nonvacuous_accuracy (test_serve.Tests.test_gate_nonvacuous_accuracy) ... ok
test_gate_pass (test_serve.Tests.test_gate_pass) ... ok
test_http (test_serve.Tests.test_http) ... ok
test_parser (test_serve.Tests.test_parser) ... ok

----------------------------------------------------------------------
Ran 15 tests in 0.204s

OK
```

Tested source SHA-256:

```text
0e8559fa4969a4e53b6b3993bec1e1873614c2466fa0aa2fb1c05acd3db3ead8  serve.py
23b89c145c392421b7b2653624c7a8930b36dfa7c5d11d0d33f12ca8a7742f8f  test_serve.py
debdd4066ef5aba2630d2f42cd4a8b9d66a1f7e55d767b659446b7653a55e22b  matrix_bench.py
```

GitHub blobs for all three modified/added Python files matched local git hash-object. The local test does not exercise full runtime fingerprint acquisition from a complete checkout with transformers, actual native dispatch, model import, serving with real weights, or NPU numerics.

Native verdict: **PENDING_HARDWARE**.
