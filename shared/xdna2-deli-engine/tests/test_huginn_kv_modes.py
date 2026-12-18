"""Regression tests for HuginnNPURunner KV cache modes (per_loop, last_loop, compress_anchor_4/8)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from npu_deli.huginn_runner import HuginnNPURunner, format_huginn_chat, precompute_huginn_freqs_cis


def _kl_from_logits(logits_ref: torch.Tensor, logits_cmp: torch.Tensor) -> float:
    log_p = F.log_softmax(logits_ref.float(), dim=-1)
    log_q = F.log_softmax(logits_cmp.float(), dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum(dim=-1).mean().item())


def _build_tiny_runner() -> HuginnNPURunner:
    class _TinyStore:
        def __init__(self, d: int = 16, inter: int = 32, vocab: int = 32) -> None:
            torch.manual_seed(7)
            self._w = {
                "emb": torch.randn(vocab, d) * 0.1,
                "transformer.adapter.weight": torch.randn(d, 2 * d) * 0.05,
                "lm_head.weight": torch.randn(vocab, d) * 0.05,
            }
            self.scalars = {"transformer.ln_f.weight": torch.ones(d)}
            for stage, cnt in (("prelude", 1), ("core_block", 1), ("coda", 1)):
                for i in range(cnt):
                    p = f"transformer.{stage}.{i}"
                    self._w[f"{p}.attn.Wqkv.weight"] = torch.randn(3 * d, d) * 0.05
                    self._w[f"{p}.attn.proj.weight"] = torch.randn(d, d) * 0.05
                    self._w[f"{p}.mlp.gate_proj.weight"] = torch.randn(inter, d) * 0.05
                    self._w[f"{p}.mlp.up_proj.weight"] = torch.randn(inter, d) * 0.05
                    self._w[f"{p}.mlp.proj.weight"] = torch.randn(d, inter) * 0.05
                    for n in range(1, 5):
                        self.scalars[f"{p}.norm_{n}.weight"] = torch.ones(d)
                    self.scalars[f"{p}.attn.qk_bias"] = torch.zeros(2, 1, 2, d // 2)
            self._use_rtm2 = False

        def embed(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids, self._w["emb"])

        def dequant_q4_1_cpu(self, name: str) -> torch.Tensor:
            return self._w[name]

    r = object.__new__(HuginnNPURunner)
    r.hidden_size, r.num_heads, r.num_kv_heads, r.head_dim, r.kv_groups = 16, 2, 2, 8, 1
    r.intermediate_size, r.n_prelude, r.n_core, r.n_coda = 32, 1, 1, 1
    r.mean_recurrence, r.vocab_size, r.norm_eps, r.rope_base = 10, 32, 1e-6, 50000.0
    r.qk_bias_enabled, r.block_size, r.embed_scale, r.init_std = True, 64, 4.0, 0.05
    r.use_npu, r.fast_mode, r.backend, r._owns_backend, r.stream_layers = False, False, None, False, False
    r.store = _TinyStore()
    r._scalars_f32 = {k: v.float().contiguous() for k, v in r.store.scalars.items()}
    r._freqs_cis = precompute_huginn_freqs_cis(8, 64, 50000.0)
    return r


def test_huginn_kv_mode_aliases_and_commit_semantics() -> None:
    r = _build_tiny_runner()
    ids_p = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    ids_d = torch.tensor([[5]], dtype=torch.long)

    kv_full: dict = {}
    _ = r.forward(ids_p, n_loops=10, kv_cache=kv_full, pos_offset=0, kv_mode="per_loop", init_scale=0.0, use_npu=False)
    ref_step1 = r.forward(ids_d, n_loops=10, kv_cache=kv_full, pos_offset=4, kv_mode="per_loop", init_scale=0.0, use_npu=False)

    for mode, expected_slots in (("last_loop", 1), ("compress_anchor_4", 5), ("compress_anchor_8", 9)):
        kv: dict = {}
        _ = r.forward(ids_p, n_loops=10, kv_cache=kv, pos_offset=0, kv_mode=mode, init_scale=0.0, use_npu=False)
        out1 = r.forward(ids_d, n_loops=10, kv_cache=kv, pos_offset=4, kv_mode=mode, init_scale=0.0, use_npu=False)
        core_keys = sorted(k for k in kv if k[0] == "core")
        assert len(core_keys) == expected_slots
        assert all(kv[k][0].shape[2] == 5 for k in core_keys)
        kl = _kl_from_logits(ref_step1[0, -1], out1[0, -1])
        assert kl < 0.05, f"Unexpectedly high KL={kl:.4f} for {mode}"


@pytest.mark.skipif(
    os.environ.get("HUGINN_LIVE_KV_TEST", "0") != "1",
    reason="Set HUGINN_LIVE_KV_TEST=1 to run live XDNA2 NPU Huginn-0125 KV regression",
)
def test_huginn_live_npu_kv_modes_regression() -> None:
    from tokenizers import Tokenizer
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    models_env = os.environ.get("NPU_DELI_MODELS_DIR", "")
    if not models_env:
        pytest.skip("Set NPU_DELI_MODELS_DIR to run live XDNA2 NPU KV-mode regression")
    model_dir = Path(models_env) / "huginn-0125-npu"
    if not model_dir.exists():
        pytest.skip(f"Missing {model_dir}")

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    prompts = [
        "What is the capital of France? Answer in one short sentence.",
        "Compute 17 * 23 and give only the final integer.",
        "If x = 4 and y = x + 9, what is y?",
    ]

    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    runner = HuginnNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=True)
    try:
        n_loops = 16
        last_loop_kls = []
        anchor4_kls = []
        anchor4_exact_matches = 0

        for prompt in prompts:
            chat = format_huginn_chat(prompt)
            ids = torch.tensor([list(tok.encode(chat, add_special_tokens=False).ids)], dtype=torch.long)

            # Decode step-1 logit KL comparison (init_scale=0.0 for deterministic exact KV comparison)
            kv_ref: dict = {}
            l0_ref = runner.forward(ids, n_loops=n_loops, kv_cache=kv_ref, pos_offset=0, kv_mode="per_loop", init_scale=0.0)
            tok0 = torch.tensor([[int(l0_ref[0, -1].argmax().item())]], dtype=torch.long)
            l1_ref = runner.forward(tok0, n_loops=n_loops, kv_cache=kv_ref, pos_offset=ids.shape[1], kv_mode="per_loop", init_scale=0.0)

            kv_last: dict = {}
            _ = runner.forward(ids, n_loops=n_loops, kv_cache=kv_last, pos_offset=0, kv_mode="last_loop", init_scale=0.0)
            l1_last = runner.forward(tok0, n_loops=n_loops, kv_cache=kv_last, pos_offset=ids.shape[1], kv_mode="last_loop", init_scale=0.0)
            last_loop_kls.append(_kl_from_logits(l1_ref[0, -1], l1_last[0, -1]))

            kv_a4: dict = {}
            _ = runner.forward(ids, n_loops=n_loops, kv_cache=kv_a4, pos_offset=0, kv_mode="compress_anchor_4", init_scale=0.0)
            l1_a4 = runner.forward(tok0, n_loops=n_loops, kv_cache=kv_a4, pos_offset=ids.shape[1], kv_mode="compress_anchor_4", init_scale=0.0)
            anchor4_kls.append(_kl_from_logits(l1_ref[0, -1], l1_a4[0, -1]))

            # 8-token greedy sequence parity
            seq_ref = runner.generate_greedy(ids, max_new_tokens=8, n_loops=n_loops, kv_mode="per_loop", init_scale=0.0)
            seq_a4 = runner.generate_greedy(ids, max_new_tokens=8, n_loops=n_loops, kv_mode="compress_anchor_4", init_scale=0.0)
            if seq_ref == seq_a4:
                anchor4_exact_matches += 1

        max_last_kl = max(last_loop_kls)
        max_a4_kl = max(anchor4_kls)
        print(
            f"[LIVE HUGINN KV] last_loop_kls={last_loop_kls} (max={max_last_kl:.5f}) | "
            f"anchor4_kls={anchor4_kls} (max={max_a4_kl:.5f}) | exact={anchor4_exact_matches}/{len(prompts)}"
        )
        assert max_last_kl < 0.10, f"last_loop decode_step1_kl_vs_per_loop too high: {last_loop_kls}"
        assert max_a4_kl < 0.03, f"compress_anchor_4 decode_step1_kl_vs_per_loop too high: {anchor4_kls}"
        assert anchor4_exact_matches == len(prompts), f"Expected 3/3 exact sequence match, got {anchor4_exact_matches}/3"
    finally:
        runner.close()
        backend.close()
