# VOLTRON-NPU-02 local CPU contract-test receipt

Scope: synthetic embeddings and fake benchmark callbacks only, PyTorch 2.10.0+cpu, Linux container. The current environment has no Voltron checkpoint, transformers, AMD XRT tools, or NPU device. No live model or XDNA2 throughput measurement was attempted.

Command from the model directory:
```sh
python -m py_compile memory_int8.py matrix_bench.py test_memory_int8.py test_matrix_bench.py
python -m unittest discover -v -p 'test_memory_int8.py'
python -m unittest discover -v -p 'test_matrix_bench.py'
```

The combined new-test directory invocation returned exit 0:
```text
test_independent_uncached_prefixes (test_matrix_bench.Tests.test_independent_uncached_prefixes) ... ok
test_matched_prefix_and_greedy (test_matrix_bench.Tests.test_matched_prefix_and_greedy) ... ok
test_roster_stable_and_strict (test_matrix_bench.Tests.test_roster_stable_and_strict) ... ok
test_direct_weight_unsupported (test_memory_int8.Tests.test_direct_weight_unsupported) ... ok
test_mismatch_rolls_back (test_memory_int8.Tests.test_mismatch_rolls_back) ... ok
test_native_hash_history_and_release (test_memory_int8.Tests.test_native_hash_history_and_release) ... ok
test_nonfinite_and_multilayer (test_memory_int8.Tests.test_nonfinite_and_multilayer) ... ok
test_row_error_tiny_zero_and_storage (test_memory_int8.Tests.test_row_error_tiny_zero_and_storage) ... ok

----------------------------------------------------------------------
Ran 8 tests in 0.212s

OK
```

Exact tested source SHA256:
```text
41383834ab0bbf61ed5022a28de251931d4acc3754366c6b9621b625e619d06e  matrix_bench.py
d97b24639bb973f2c24663058caef33f55dff219f2fbee9bd63910a756f381c9  memory_int8.py
b349d5e2fa0098a89532aa50d1cc9dff3329ae1f76ab1fcae3fa2d4cc4d0d3f9  test_matrix_bench.py
3401262daf7c21daf2f8069a3ba8d0aced7c525b6962a7e99e7e71597ef1d650  test_memory_int8.py
```

Remote Git blob SHA1s matched local git hash-object for all four source files.

The prior runner's five tests are documented in README.md; they were not replayed in this container. Native gate: pending.
