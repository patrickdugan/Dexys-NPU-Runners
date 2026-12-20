"""Unit tests for Q4_1 packing/dequant, deli-slice sphere-preserving hooks, and EvalMath schema."""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from npu_deli.deli_hooks import DeliHookBus, SliceSite, make_sphere_preserving_patch
from npu_deli.q4_1 import dequant_q4_1_nx, pack_q4_1_nx, reorder_q4_1_for_dequant


def test_q4_1_roundtrip_and_reorder_inverse() -> None:
    torch.manual_seed(0)
    N, K = 256, 512
    w = torch.randn(N, K) * 0.05
    blocks, rel_l2 = pack_q4_1_nx(w)
    assert blocks.shape == (N // 32, K // 256, 5120)
    assert rel_l2 < 0.09

    w_hat = dequant_q4_1_nx(blocks)
    cos = F.cosine_similarity(w_hat.reshape(-1), w.reshape(-1), dim=0).item()
    assert cos > 0.996

    reordered = reorder_q4_1_for_dequant(blocks, vertical_blocks=2, interleave_bytes=0)
    # Exact inverse of reorder_q4_1_for_dequant(vertical_blocks=2)
    p_blocks, u_blocks = N // 32, K // 256
    inv = reordered.reshape(p_blocks // 2, u_blocks, 2, 5120).transpose(0, 2, 1, 3).reshape(p_blocks, u_blocks, 5120)
    assert (inv == blocks).all()


def test_sphere_preserving_patch_exact_dose_and_radius() -> None:
    torch.manual_seed(1)
    B, S, D = 8, 5, 256
    h = torch.randn(B, S, D, dtype=torch.bfloat16)
    # Normalize last token to exact radius 1.0 (like Dory nGPT)
    h[:, -1, :] = F.normalize(h[:, -1, :].float(), dim=-1).to(torch.bfloat16)

    u = torch.randn(B, D)
    dose = 0.35
    bus = DeliHookBus()
    patch = make_sphere_preserving_patch(u, dose_l2=dose, token_index=-1, name="test_patch")
    bus.add_intervention(lambda s: s.stage == "loop_exit", patch)
    bus.add_capture(lambda s: s.stage == "loop_exit", last_token_only=True)

    site = SliceSite("loop_exit", -1, 0, "loop_boundary")
    h_out = bus.emit(site, h)

    assert len(bus.receipts) == 1
    r = bus.receipts[0]
    # Exact delivered L2 within bf16 rounding tolerance
    assert abs(r.delivered_l2_mean - dose) < 0.01
    assert r.radius_rel_change_max < 0.01
    # Earlier tokens strictly untouched!
    assert torch.equal(h_out[:, :-1, :], h[:, :-1, :])
    assert site in bus.captures


def test_bpd_factor_flow_integration_fixture() -> None:
    """Verify exact INK-BPD-06 factor_flow.py closure with our TiedComponentLinear wiring."""
    import sys
    from pathlib import Path
    bpd_root = Path(os.environ.get("BPD_REPO_DIR", "./BPD"))
    if not bpd_root.exists():
        return
    if str(bpd_root) not in sys.path:
        sys.path.insert(0, str(bpd_root))
    from mechinterp.bpd.components import TiedComponentLinear
    from mechinterp.bpd.experiments.inkling_component_flow.factor_flow import (
        ExecutionSite,
        ReaderSpec,
        clean_target_writes,
        component_direction_patch,
        component_reader_flow,
        patch_reader_audit,
    )

    torch.manual_seed(42)
    d_in, d_out, C = 64, 32, 8
    lin = torch.nn.Linear(d_in, d_out, bias=False, dtype=torch.float64)
    bpd_mod = TiedComponentLinear(lin, c=C, init_svd=False)
    bpd_mod.V = torch.nn.Parameter(torch.randn(d_in, C, dtype=torch.float64) * 0.1)
    bpd_mod.U = torch.nn.Parameter(torch.randn(C, d_out, dtype=torch.float64) * 0.1)
    x = torch.randn(d_in, dtype=torch.float64)
    y = x @ lin.weight.T
    s_w = ExecutionSite("r0", "ckpt", "ex", 3, 0, 10, "mlp.down_proj", "depth")
    s_r = ExecutionSite("r0", "ckpt", "ex", 3, 1, 1, "attn.q_proj", "depth")
    ledger = clean_target_writes(bpd_mod, x, y, s_w)
    assert ledger.native_output_max_abs_error < 1e-12
    b2 = torch.randn(d_out, dtype=torch.float64)
    b3 = torch.randn(d_out, dtype=torch.float64)
    reader = ReaderSpec(s_r, ("Q0", "Q1"), torch.randn(2, d_out, dtype=torch.float64), eps=1e-5)
    flow = component_reader_flow(ledger, reader, b2, b3, b3 - y)
    assert flow["factor_block_max_abs_error"] < 1e-12
    delta = component_direction_patch(ledger, 0, 0.05, orientation=-1)
    audit = patch_reader_audit(reader, b2, b3, delta, max_dose=0.06, source_site=s_w)
    assert audit["decomposition_max_abs_error"] < 1e-12


def test_basil_online_softmax_entropy_and_rotary() -> None:
    """Verify Basil-1B chunked streaming online-softmax/entropy & halved RoPE match FP64 exact reference."""
    import torch
    from npu_deli.basil_runner import _apply_rotary_halved, _timestep_sinusoidal

    torch.manual_seed(7)
    M, V = 16, 4096
    logits = torch.randn(M, V, dtype=torch.float32) * 3.5 + 12.0  # large offset tests cancellation resistance

    # Exact FP64 reference
    probs64 = F.softmax(logits.double(), dim=-1)
    ref_score, ref_idx = probs64.max(dim=-1)
    ref_ent = -(probs64 * probs64.clamp_min(1e-30).log()).sum(dim=-1)

    # Chunked online accumulation across 4 chunks (exact logic of DeliWeightStore.lm_head_top1_entropy)
    m_glob = torch.full((M,), float("-inf"), dtype=torch.float32)
    l_glob = torch.zeros((M,), dtype=torch.float32)
    d_glob = torch.zeros((M,), dtype=torch.float32)
    idx_glob = torch.zeros((M,), dtype=torch.long)
    for r0 in range(0, V, 1024):
        y = logits[:, r0 : r0 + 1024]
        mc, ic = y.max(dim=-1)
        ic = ic + r0
        shifted = y - mc.unsqueeze(-1)
        ec = torch.exp(shifted)
        lc = ec.sum(dim=-1)
        dc = (ec * shifted).sum(dim=-1)
        m_new = torch.maximum(m_glob, mc)
        better = mc > m_glob
        tied = (mc == m_glob) & (ic < idx_glob)
        idx_glob = torch.where(better | tied, ic, idx_glob)
        w_old = torch.where(l_glob > 0, torch.exp(m_glob - m_new), torch.zeros_like(m_new))
        w_cur = torch.exp(mc - m_new)
        d_old = torch.where(l_glob > 0, w_old * (d_glob + (m_glob - m_new) * l_glob), torch.zeros_like(m_new))
        d_cur = w_cur * (dc + (mc - m_new) * lc)
        l_glob = l_glob * w_old + lc * w_cur
        d_glob = d_old + d_cur
        m_glob = m_new

    score = 1.0 / l_glob.clamp_min(1e-12)
    ent = (torch.log(l_glob.clamp_min(1e-12)) - d_glob / l_glob.clamp_min(1e-12)).clamp_min(0.0)
    assert torch.equal(idx_glob, ref_idx)
    assert (score - ref_score.float()).abs().max().item() < 1e-5
    assert (ent - ref_ent.float()).abs().max().item() < 1e-4

    # Halved RoPE preserves L2 norm strictly
    x = torch.randn(2, 4, 8, 64)
    ang = torch.randn(2, 1, 8, 32)
    y = _apply_rotary_halved(x, ang.cos(), ang.sin())
    assert (y.norm(dim=-1) - x.norm(dim=-1)).abs().max().item() < 1e-5

    # Timestep sinusoidal embedding shape & finiteness
    te = _timestep_sinusoidal(torch.tensor([0.0, 0.5, 3.0]), dim=256)
    assert te.shape == (3, 256) and torch.isfinite(te).all()


def test_basil_duo_top2_res_and_presets() -> None:
    from npu_deli.basil_runner import (
        BASIL_BATCHED_MODES,
        BASIL_DAG_PRESETS,
        BASIL_DECODE_PRESETS,
        BasilDuoNPURunner,
        BasilNPURunner,
        _build_res_mask,
        eb_accept_mask,
    )

    assert BasilDuoNPURunner is BasilNPURunner
    for m in ("stepwise", "lossless", "dag_order", "dag_tree", "prefix_eb", "gated_of", "self_of", "ancestral", "res"):
        assert m in BASIL_DECODE_PRESETS
    assert "dag_order" in BASIL_DAG_PRESETS and "dag_tree" in BASIL_DAG_PRESETS
    assert "eb_t030" in BASIL_BATCHED_MODES

    # Verify chunked streaming top-2 + entropy reduction matches full FP64 softmax
    torch.manual_seed(7)
    logits = torch.randn(5, 300, dtype=torch.float32) * 3.0
    probs_ref = torch.softmax(logits.double(), dim=-1)
    top2_ref = torch.topk(probs_ref, k=2, dim=-1, largest=True, sorted=True)
    ent_ref = -(probs_ref * probs_ref.clamp_min(1e-30).log()).sum(dim=-1)

    M, N = logits.shape
    m1 = torch.full((M,), float("-inf"))
    m2 = torch.full((M,), float("-inf"))
    idx1 = torch.full((M,), N + 1, dtype=torch.long)
    idx2 = torch.full((M,), N + 1, dtype=torch.long)
    l_glob = torch.zeros((M,))
    d_glob = torch.zeros((M,))
    for r0 in range(0, N, 64):
        yc = logits[:, r0 : min(r0 + 64, N)]
        tv = torch.topk(yc, k=2, dim=-1, largest=True, sorted=True)
        mc1, ic1 = tv.values[:, 0], tv.indices[:, 0].long() + r0
        mc2, ic2 = tv.values[:, 1], tv.indices[:, 1].long() + r0
        shifted = yc - mc1.unsqueeze(-1)
        ec = torch.exp(shifted)
        lc = ec.sum(dim=-1)
        dc = (ec * shifted).sum(dim=-1)
        m1_new = torch.maximum(m1, mc1)
        w_old = torch.where(l_glob > 0, torch.exp(m1 - m1_new), torch.zeros_like(m1_new))
        w_cur = torch.exp(mc1 - m1_new)
        d_old = torch.where(l_glob > 0, w_old * (d_glob + (m1 - m1_new) * l_glob), torch.zeros_like(m1_new))
        d_cur = w_cur * (dc + (mc1 - m1_new) * lc)
        l_glob = l_glob * w_old + lc * w_cur
        d_glob = d_old + d_cur
        new_beats_1 = (mc1 > m1) | ((mc1 == m1) & (ic1 < idx1))
        cand2_a = (m1 > mc2) | ((m1 == mc2) & (idx1 < ic2))
        cand2_b = (mc1 > m2) | ((mc1 == m2) & (ic1 < idx2))
        m2 = torch.where(new_beats_1, torch.where(cand2_a, m1, mc2), torch.where(cand2_b, mc1, m2))
        idx2 = torch.where(new_beats_1, torch.where(cand2_a, idx1, ic2), torch.where(cand2_b, ic1, idx2))
        idx1 = torch.where(new_beats_1, ic1, idx1)
        m1 = m1_new

    p1 = 1.0 / l_glob
    p2 = torch.exp((m2 - m1).clamp(max=0.0)) / l_glob
    ent = (torch.log(l_glob) - d_glob / l_glob).clamp_min(0.0)
    assert torch.equal(idx1, top2_ref.indices[:, 0])
    assert torch.equal(idx2, top2_ref.indices[:, 1])
    assert (p1 - top2_ref.values[:, 0].float()).abs().max().item() < 1e-5
    assert (p2 - top2_ref.values[:, 1].float()).abs().max().item() < 1e-5
    assert (ent - ent_ref.float()).abs().max().item() < 1e-4

    # Verify RES Eq. (6) acceptance mask and simultaneous-encode causal+bidirectional mask
    acc = eb_accept_mask(torch.tensor([0.05, 0.08, 0.50, 1.20]), gamma=0.15)
    assert acc.tolist() == [True, True, True, False]
    rmask = _build_res_mask(cache_len=4, l_prev=3, w_den=2)
    assert rmask.shape == (1, 1, 5, 9)
    assert rmask[0, 0, 0, :5].all() and not rmask[0, 0, 0, 5:].any()
    assert rmask[0, 0, 3:, :].all()


def test_nanbeige_gguf_name_mapping() -> None:
    from npu_deli.gguf_store import _gguf_to_hf_nanbeige_name

    assert _gguf_to_hf_nanbeige_name("token_embd.weight") == "model.embed_tokens.weight"
    assert _gguf_to_hf_nanbeige_name("output.weight") == "lm_head.weight"
    assert _gguf_to_hf_nanbeige_name("output_norm.weight") == "model.norm.weight"
    assert _gguf_to_hf_nanbeige_name("blk.5.attn_q.weight") == "model.layers.5.self_attn.q_proj.weight"
    assert _gguf_to_hf_nanbeige_name("blk.5.attn_q_norm.weight") == "model.layers.5.self_attn.q_norm.weight"
    assert _gguf_to_hf_nanbeige_name("blk.5.attn_k_norm.weight") == "model.layers.5.self_attn.k_norm.weight"
    assert _gguf_to_hf_nanbeige_name("blk.21.ffn_down.weight") == "model.layers.21.mlp.down_proj.weight"


def test_qwen3_embed_and_theta_tokenizer_roundtrip() -> None:
    import torch.nn as nn
    from npu_deli.converter import MODEL_SPECS, _canonical_qwen3_embed_name, _is_theta_scalar_matrix
    from npu_deli.qwen3_embed_runner import format_qwen3_instruct, theta_layer_string
    from npu_deli.theta_runner import (
        ThetaTokenizer,
        attach_theta_signals,
        make_theta_windows,
        stitch_theta_windows,
    )

    assert "qwen3-embed-8b" in MODEL_SPECS
    for k in ("theta-200m", "theta-1b", "theta-3b"):
        assert k in MODEL_SPECS
    assert _canonical_qwen3_embed_name("embed_tokens.weight") == "model.embed_tokens.weight"
    assert _canonical_qwen3_embed_name("layers.35.self_attn.q_norm.weight") == "model.layers.35.self_attn.q_norm.weight"
    assert _canonical_qwen3_embed_name("norm.weight") == "model.norm.weight"
    assert _is_theta_scalar_matrix("autoencoder.encoder.input_layer.weight", [1024, 256])
    assert _is_theta_scalar_matrix("autoencoder.decoder.transformer.transformer.0.adaln.linear.weight", [6144, 128])
    assert not _is_theta_scalar_matrix("autoencoder.encoder.transformer.transformer.0.attn.c_attn.weight", [3072, 1024])
    assert not _is_theta_scalar_matrix("autoencoder.encoder.position_embedding.mix.weight", [1024, 3072])
    assert format_qwen3_instruct("T", "Q") == "Instruct: T\nQuery:Q"
    assert theta_layer_string("0.weight", (16, 32)) == "name: 0.weight, shape: (16, 32)"

    # Exact lossless roundtrip of ThetaTokenizer + windowing on a mixed Conv/BN/Linear network
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.Flatten(), nn.Linear(32, 10))
    sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    tok = ThetaTokenizer()
    windows = make_theta_windows(sd, tok, window_size=2048)
    assert len(windows) >= 1 and windows[0].tokens.shape == (2048, 256)
    lape = {k: torch.randn(4096) for k, v in sd.items() if v.is_floating_point() and v.numel()}
    attach_theta_signals(windows, torch.zeros(512), lape, sd, tok, signal_dim=512)
    assert windows[0].signals["lape"].shape == (2048, 512)
    stitched = stitch_theta_windows(windows)
    rebuilt = tok.detokenize(stitched.tokens, stitched.mask, stitched.pos, sd)
    for k, v in sd.items():
        assert torch.equal(rebuilt[k], v), f"Mismatch on {k}"


def test_nemotron35_embed_math_and_specs() -> None:
    import math
    from npu_deli.converter import MODEL_SPECS, _canonical_nemotron35_embed_name
    from npu_deli.nemotron35_embed_runner import (
        compute_ministral3_yarn_inv_freq,
        compute_pixtral_axial_rope,
        get_llama_4_attn_scale,
        mark_nemotron_user_text,
        pixtral_resize_shape,
    )

    for k in ("nemotron-3.5-embed-1b", "nemotron-3.5-embed-8b", "nemotron-3-embed-1b", "nemotron-3-embed-8b"):
        assert k in MODEL_SPECS
    assert _canonical_nemotron35_embed_name("language_model.embed_tokens.weight") == "model.embed_tokens.weight"
    assert _canonical_nemotron35_embed_name("embed_tokens.weight") == "model.embed_tokens.weight"
    assert _canonical_nemotron35_embed_name("layers.0.self_attn.q_proj.weight") == "language_model.layers.0.self_attn.q_proj.weight"
    assert _canonical_nemotron35_embed_name("vision_tower.patch_conv.weight") == "vision_tower.patch_conv.weight"

    # Pixtral resize alignment to patch_size * spatial_merge_size = 28
    assert pixtral_resize_shape(1000, 2000, longest_edge=1120, eff_patch=28) == (560, 1120)
    assert pixtral_resize_shape(100, 100, longest_edge=1120, eff_patch=28) == (112, 112)
    assert mark_nemotron_user_text("[IMG] <tag>") == "[\u200cIMG] <\u200ctag>"

    # 2D axial RoPE shape and orthogonality
    cos2d, sin2d = compute_pixtral_axial_rope([(4, 6), (2, 4)], head_dim=64, rope_theta=10000.0)
    assert cos2d.shape == (32, 64) and sin2d.shape == (32, 64)
    assert torch.allclose(cos2d.pow(2) + sin2d.pow(2), torch.ones_like(cos2d), atol=1e-6)

    # YaRN inv_freq + Llama-4 scaling
    inv_freq, attn_scale = compute_ministral3_yarn_inv_freq(
        {
            "hidden_size": 2048,
            "num_attention_heads": 24,
            "head_dim": 128,
            "max_position_embeddings": 262144,
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 1000000.0,
                "factor": 16.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 16384,
            },
        }
    )
    assert inv_freq.shape == (64,) and abs(attn_scale - 1.0) < 1e-6
    s_short = get_llama_4_attn_scale(torch.tensor([0, 16383]), 0.1, 16384)
    s_long = get_llama_4_attn_scale(torch.tensor([16384]), 0.1, 16384)
    assert torch.allclose(s_short, torch.ones(2))
    assert abs(s_long.item() - (1.0 + 0.1 * math.log(2.0))) < 1e-6


def test_huginn_math_and_specs() -> None:
    from npu_deli.converter import MODEL_SPECS, _canonical_huginn_name
    from npu_deli.huginn_runner import apply_huginn_rotary, format_huginn_chat, precompute_huginn_freqs_cis

    assert "huginn" in MODEL_SPECS and "huginn-0125" in MODEL_SPECS
    assert _canonical_huginn_name("transformer.wte.weight") == "model.embed_tokens.weight"
    assert _canonical_huginn_name("transformer.adapter.weight") == "transformer.adapter.weight"

    freqs = precompute_huginn_freqs_cis(96, 16, 50000.0)
    assert freqs.shape == (1, 16, 1, 48, 2)
    q = torch.randn(1, 16, 55, 96)
    k = torch.randn(1, 16, 55, 96)
    qr, kr = apply_huginn_rotary(q, k, freqs)
    assert qr.shape == q.shape and kr.shape == k.shape
    # Complex rotation is strictly norm-preserving
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(kr.norm(dim=-1), k.norm(dim=-1), atol=1e-5)
    chat = format_huginn_chat("Hi")
    assert "<|begin_header|>Huginn<|end_header|>" in chat

    # Verify commit_kv=False reads shared KV cache on earlier loops without mutating length,
    # and compress_anchor keeps exact slots 0..anchor-1 plus 1 shared slot for r >= anchor.
    from npu_deli.huginn_runner import HuginnNPURunner

    class _TinyStore:
        def __init__(self, d: int = 16, inter: int = 32, vocab: int = 32) -> None:
            torch.manual_seed(0)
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
            return torch.nn.functional.embedding(ids, self._w["emb"])

        def dequant_q4_1_cpu(self, name: str) -> torch.Tensor:
            return self._w[name]

    r = object.__new__(HuginnNPURunner)
    r.hidden_size, r.num_heads, r.num_kv_heads, r.head_dim, r.kv_groups = 16, 2, 2, 8, 1
    r.intermediate_size, r.n_prelude, r.n_core, r.n_coda = 32, 1, 1, 1
    r.mean_recurrence, r.vocab_size, r.norm_eps, r.rope_base = 6, 32, 1e-6, 50000.0
    r.qk_bias_enabled, r.block_size, r.embed_scale, r.init_std = True, 64, 4.0, 0.05
    r.use_npu, r.fast_mode, r.backend, r._owns_backend, r.stream_layers = False, False, None, False, False
    r.store = _TinyStore()
    r._scalars_f32 = {k: v.float().contiguous() for k, v in r.store.scalars.items()}
    r._freqs_cis = precompute_huginn_freqs_cis(8, 64, 50000.0)

    # 1. last_loop: 1 shared core slot, length grows 4 -> 5 on decode, AND early loops actually read it!
    kv_last: dict = {}
    ids_p = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    ids_d = torch.tensor([[5]], dtype=torch.long)
    _ = r.forward(ids_p, n_loops=6, kv_cache=kv_last, pos_offset=0, kv_mode="last_loop", init_scale=0.0, use_npu=False)
    core_keys_last = [k for k in kv_last if k[0] == "core"]
    assert core_keys_last == [("core", 0, 0)] and kv_last[("core", 0, 0)][0].shape[2] == 4
    # Mutate cached K/V in ("core", 0, 0) and confirm r=0..4 decode output actually depends on it!
    kv_last_mod = {k: (v[0].clone(), v[1].clone()) for k, v in kv_last.items()}
    kv_last_mod[("core", 0, 0)] = (kv_last[("core", 0, 0)][0] * 0.0 + 3.0, kv_last[("core", 0, 0)][1] * 0.0 - 2.0)
    out_orig = r.forward(ids_d, n_loops=6, kv_cache=kv_last, pos_offset=4, kv_mode="last_loop", init_scale=0.0, use_npu=False)
    out_mod = r.forward(ids_d, n_loops=6, kv_cache=kv_last_mod, pos_offset=4, kv_mode="last_loop", init_scale=0.0, use_npu=False)
    assert kv_last[("core", 0, 0)][0].shape[2] == 5
    assert (out_orig - out_mod).abs().max().item() > 1e-3

    # 2. compress_anchor4 with n_loops=6: exact slots 0,1,2,3 + 1 shared slot 4, all len=5 after decode
    kv_anc: dict = {}
    _ = r.forward(ids_p, n_loops=6, kv_cache=kv_anc, pos_offset=0, kv_mode="compress_anchor4", init_scale=0.0, use_npu=False)
    _ = r.forward(ids_d, n_loops=6, kv_cache=kv_anc, pos_offset=4, kv_mode="compress_anchor4", init_scale=0.0, use_npu=False)
    core_keys_anc = sorted(k for k in kv_anc if k[0] == "core")
    assert core_keys_anc == [("core", j, 0) for j in range(5)]
    assert all(kv_anc[k][0].shape[2] == 5 for k in core_keys_anc)


def test_aleph_math_and_specs() -> None:
    from npu_deli.aleph_runner import aleph_schedule, apply_aleph_rotary
    from npu_deli.converter import MODEL_SPECS

    assert "aleph-1b" in MODEL_SPECS and "aleph-a-1b" in MODEL_SPECS
    sched = aleph_schedule(2, 1)
    assert len(sched) == 24
    assert sched == [0, *range(1, 11), *range(1, 11), 11, 12, 13]
    assert len(aleph_schedule(3, 2)) == 36

    x = torch.randn(1, 16, 8, 128)
    pos = torch.arange(8).unsqueeze(0)
    xr = apply_aleph_rotary(x, pos, rope_base=10000.0)
    assert xr.shape == x.shape
    assert torch.allclose(xr.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_hrm_text_math_and_specs() -> None:
    from npu_deli.converter import MODEL_SPECS
    from npu_deli.hrm_text_runner import apply_hrm_rotary, build_prefix_lm_mask, format_hrm_prompt

    assert "hrm-text-1b" in MODEL_SPECS and "hrm-1b" in MODEL_SPECS
    p = format_hrm_prompt("Hello", condition="synth,cot")
    assert p == "<|im_start|><|quad_end|><|object_ref_end|>Hello<|im_end|>"

    # PrefixLM mask: tokens 0..2 bidirectional (type=1), tokens 3..4 causal (type=0)
    tti = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long)
    m = build_prefix_lm_mask(tti)
    assert m.shape == (1, 1, 5, 5)
    assert m[0, 0, :3, :3].all() and not m[0, 0, :3, 3:].any()
    assert m[0, 0, 3, :4].all() and not m[0, 0, 3, 4].item()
    assert m[0, 0, 4, :].all()

    q = torch.randn(1, 12, 8, 128)
    k = torch.randn(1, 12, 8, 128)
    inv_f = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    emb = torch.cat((torch.outer(torch.arange(8.0), inv_f), torch.outer(torch.arange(8.0), inv_f)), dim=-1)
    qr, kr = apply_hrm_rotary(q, k, emb.cos()[None, None], emb.sin()[None, None])
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(kr.norm(dim=-1), k.norm(dim=-1), atol=1e-5)





