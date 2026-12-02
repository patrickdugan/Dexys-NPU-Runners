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
