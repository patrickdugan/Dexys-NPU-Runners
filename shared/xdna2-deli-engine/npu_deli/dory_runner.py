"""ANE-Inspired Deli-Sliced AMD XDNA2 NPU Runner for NVIDIA-Nemotron-Labs-Dory1.0-4B."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from npu_deli.batched_utils import (
    ensure_kv_capacity,
    expand_prefix_kv_cache,
    left_pad_prompts,
    sample_from_topk,
)
from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.weights import DeliWeightStore
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


def _l2_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x if x.dtype == torch.float32 else x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)


def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)).to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _build_rope(seq_len: int, head_dim: int, theta: float, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(offset, offset + seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


@dataclass
class DoryInputCheckpoint:
    """Cached output of Dory's 8-layer Input block for ultra-fast deli-sliced recurrent replays."""
    h_in: torch.Tensor                 # [B, S, H] after layer 7
    input_hidden_states: torch.Tensor  # L2Norm(h_in), reinjected into each loop
    seq_len: int


class DoryNPURunner:
    """Deli-sliced AMD XDNA2 NPU runner for Dory 1.0-4B (nGPT I-R-O looped transformer)."""

    def __init__(
        self,
        model_dir: Path,
        backend: Optional[Xdna2DeliBackend] = None,
        use_npu: bool = True,
        fast_mode: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.use_npu = use_npu and (backend is not None)
        self.fast_mode = fast_mode
        if self.fast_mode:
            configure_low_cpu_host(1)
        self.store = DeliWeightStore(model_dir, backend=backend if self.use_npu else None, preload_npu_bos=self.use_npu)
        cfg = self.store.config

        self.vocab_size = int(cfg["vocab_size"])
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.sliding_window = int(cfg["sliding_window"])
        self.init_range = float(cfg.get("initializer_range", 0.0177))
        self.ngpt_alpha_init = float(cfg.get("ngpt_alpha_init", 0.05))

        raw_types = cfg["layer_types"]
        if "mlp" in raw_types:
            self.layer_types = raw_types[::2]
            self.num_layers = int(cfg["num_hidden_layers"]) // 2
            self.n_input = int(cfg["n_input_layers"]) // 2
            self.n_recurrent = int(cfg["n_recurrent_layers"]) // 2
            self.n_output = int(cfg["n_output_layers"]) // 2
        else:
            self.layer_types = list(raw_types)
            self.num_layers = int(cfg["num_hidden_layers"])
            self.n_input = int(cfg["n_input_layers"])
            self.n_recurrent = int(cfg["n_recurrent_layers"])
            self.n_output = int(cfg["n_output_layers"])

        self.default_loops = int(cfg.get("n_recurrent_loops", 2))
        self.rope_thetas = {
            k: float(v["rope_theta"]) for k, v in cfg["rope_parameters"].items()
        }

        # Precompute exact nGPT scale constants once in FP32 (zero per-token scalar recomputation!)
        self.sqk_scale = (self.head_dim ** 0.5) / self.init_range
        self.s_gate_scale = (self.hidden_size ** 0.25) / self.init_range
        self.suv_scale = self.hidden_size ** 0.5
        self.lambda_scale = self.ngpt_alpha_init / self.init_range
        self.logit_scale_factor = 1.0 / self.init_range
        self.attn_scaling = self.head_dim ** -0.5

        sc = self.store.scalars
        self._logit_scale_f32 = (sc["lm_head.logit_scale"].float() * self.logit_scale_factor).contiguous()
        self._layer_consts = []
        self._layer_q_scale_flat = []
        self._layer_qkvg_names = []
        self._layer_gu_names = []
        self._layer_o_names = []
        self._layer_down_names = []
        for i in range(self.num_layers):
            pfx = f"model.layers.{i}"
            qs = (sc[f"{pfx}.self_attn.sqk"].float() * self.sqk_scale).square().contiguous()
            gs = (sc[f"{pfx}.self_attn.s_gate"].float() * self.s_gate_scale).square().contiguous()
            ar = (sc[f"{pfx}.lambda_1"].float() * self.lambda_scale).abs().contiguous()
            sg = (sc[f"{pfx}.mlp.suv_gate"].float() * self.suv_scale).contiguous()
            su = (sc[f"{pfx}.mlp.suv_up"].float() * self.suv_scale).contiguous()
            mr = (sc[f"{pfx}.lambda_2"].float() * self.lambda_scale).abs().contiguous()
            self._layer_q_scale_flat.append(qs.reshape(-1).contiguous())
            self._layer_consts.append((
                qs.view(1, self.num_heads, 1, self.head_dim),
                gs, ar, sg, su, mr,
            ))
            qkvg = [
                f"{pfx}.self_attn.q_proj.weight",
                f"{pfx}.self_attn.k_proj.weight",
                f"{pfx}.self_attn.v_proj.weight",
                f"{pfx}.self_attn.gate_proj.weight",
            ]
            gu = [f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight"]
            self._layer_qkvg_names.append(qkvg)
            self._layer_gu_names.append(gu)
            self._layer_o_names.append(f"{pfx}.self_attn.o_proj.weight")
            self._layer_down_names.append(f"{pfx}.mlp.down_proj.weight")

        # Fuse sibling NPU projections (q+k+v+g -> 1 BO, gate+up -> 1 BO) on mm_rtm2_glu (8 -> 4 launches/layer!)
        if self.use_npu and self.store._use_rtm2:
            self.store.fuse_projections(
                self._layer_qkvg_names + self._layer_gu_names,
                drop_originals=self.fast_mode,
            )

        # Precompute RoPE tables (4096 positions, grows lazily if exceeded)
        self._rope_tables: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
            lt: _build_rope(4096, self.head_dim, th, offset=0) for lt, th in self.rope_thetas.items()
        }

    def _get_rope(self, seq_len: int, offset: int) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        need = offset + seq_len
        out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for lt, th in self.rope_thetas.items():
            cos_t, sin_t = self._rope_tables[lt]
            if need > cos_t.shape[0]:
                new_len = max(need, cos_t.shape[0] * 2)
                cos_t, sin_t = _build_rope(new_len, self.head_dim, th, offset=0)
                self._rope_tables[lt] = (cos_t, sin_t)
            out[lt] = (
                cos_t[offset : need].unsqueeze(0).unsqueeze(0),
                sin_t[offset : need].unsqueeze(0).unsqueeze(0),
            )
        return out

    def _get_rope_positions(self, pos_ids: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        need = int(pos_ids.max().item()) + 1
        idx = pos_ids.clamp_min(0)
        out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for lt, th in self.rope_thetas.items():
            cos_t, sin_t = self._rope_tables[lt]
            if need > cos_t.shape[0]:
                new_len = max(need, cos_t.shape[0] * 2)
                cos_t, sin_t = _build_rope(new_len, self.head_dim, th, offset=0)
                self._rope_tables[lt] = (cos_t, sin_t)
            out[lt] = (cos_t[idx].contiguous(), sin_t[idx].contiguous())
        return out

    def _run_layer(
        self,
        h: torch.Tensor,
        layer_idx: int,
        stage: str,
        loop_idx: int,
        rope_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        kv_cache: Optional[Dict[Tuple[int, int], list]],
        hooks: Optional[DeliHookBus],
        kv_mode: str = "per_loop",
        is_last_loop: bool = True,
        use_npu: Optional[bool] = None,
        start_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        B, S, H = h.shape
        ltype = self.layer_types[layer_idx]
        cos_b, sin_b = rope_cache[ltype]
        q_scale, gate_scale, attn_rate, suv_gate, suv_up, mlp_rate = self._layer_consts[layer_idx]

        # Fast zero-PyTorch C++ AVX2 decode path for S == 1 with KV cache on mm_rtm2_glu!
        if (
            S == 1
            and kv_cache is not None
            and npu
            and self.store._use_rtm2
            and self.store.backend is not None
            and active_hooks is None
            and tuple(self._layer_qkvg_names[layer_idx]) in self.store._fused_bos
            and tuple(self._layer_gu_names[layer_idx]) in self.store._fused_bos
        ):
            b_eng = self.store.backend
            h2d = (h if h.dtype == torch.float32 else h.float()).reshape(B, H).contiguous().clone()
            h_bf = torch.empty((B, H), dtype=torch.bfloat16)
            b_eng.l2norm_f32_to_bf16(h2d, h_bf, inplace_f32=True)
            qkvg_cat, slices = self.store.linear_fused_raw(h_bf, self._layer_qkvg_names[layer_idx])
            k_off = slices[0][1]
            v_off = k_off + slices[1][1]
            g_off = v_off + slices[2][1]

            cache_loop = 0 if (stage != "recurrent" or kv_mode == "last_loop") else loop_idx
            key_id = (layer_idx, cache_loop)
            should_write = (kv_mode != "last_loop" or is_last_loop or stage != "recurrent")
            prev_len = kv_cache[key_id][2] if key_id in kv_cache else 0
            kb, vb = ensure_kv_capacity(kv_cache, key_id, B, self.num_kv_heads, self.head_dim, prev_len + 1)
            if should_write:
                kv_cache[key_id][2] = prev_len + 1

            wpos = torch.full((B,), prev_len, dtype=torch.int32)
            spos = start_pos.to(torch.int32).contiguous() if start_pos is not None else torch.zeros((B,), dtype=torch.int32)
            if ltype == "sliding_attention":
                spos = torch.maximum(spos, (wpos - self.sliding_window + 1).clamp_min(0))
            cos2d = cos_b.expand(B, 1, 1, self.head_dim).reshape(B, self.head_dim).contiguous()
            sin2d = sin_b.expand(B, 1, 1, self.head_dim).reshape(B, self.head_dim).contiguous()
            attn_bf = torch.empty((B, self.num_heads * self.head_dim), dtype=torch.bfloat16)
            b_eng.fused_gqa_decode(
                qkvg_cat, k_off, v_off, self.num_heads, self.num_kv_heads, self.head_dim,
                cos2d, sin2d, kb, vb, wpos, spos, should_write, self.attn_scaling, attn_bf,
                q_scale=self._layer_q_scale_flat[layer_idx], l2_norm_qk=True,
                g_col_offset=g_off, gate_scale=gate_scale,
            )
            o_bf = self.store.linear(attn_bf, self._layer_o_names[layer_idx], act_mode=0, use_npu=True)
            b_eng.dory_interp_l2norm(h2d, o_bf, attn_rate, h_bf, norm_next=True)
            gu_cat, gu_slices = self.store.linear_fused_raw(h_bf, self._layer_gu_names[layer_idx])
            mlp_in_bf = torch.empty((B, self.intermediate_size), dtype=torch.bfloat16)
            b_eng.dory_silu_l2norm(mlp_in_bf, gu_cat, gu_slices[0][1], suv_gate, suv_up)
            mlp_bf = self.store.linear(mlp_in_bf, self._layer_down_names[layer_idx], act_mode=0, use_npu=True)
            b_eng.dory_interp_l2norm(h2d, mlp_bf, mlp_rate, None, norm_next=False)
            return h2d.view(B, 1, H)

        # Pre-attention L2Norm (keep in FP32 on host for fast CPU vector ops; NPU casts at DMA boundary)
        h_f = _l2_norm_f32(h)
        if active_hooks is not None:
            h_f = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "resid_pre"), h_f.to(torch.bfloat16)).float()

        # Fused Q+K+V+G NPU projection (1 XRT launch on mm_rtm2_glu!)
        q, k, v, g = self.store.linear_multi(h_f, self._layer_qkvg_names[layer_idx], use_npu=npu)

        q = _l2_norm_f32(q.view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)
        k = _l2_norm_f32(k.view(B, S, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v.float().view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE + nGPT sqk scaling in FP32
        q = ((q * cos_b) + (_rotate_half(q) * sin_b)) * q_scale
        k = (k * cos_b) + (_rotate_half(k) * sin_b)

        # Pre-allocated chunked FP32 KV cache (zero torch.cat per token!)
        if kv_cache is not None:
            cache_loop = 0 if (stage != "recurrent" or kv_mode == "last_loop") else loop_idx
            key_id = (layer_idx, cache_loop)
            should_write = (kv_mode != "last_loop" or is_last_loop or stage != "recurrent")
            entry = kv_cache.get(key_id)
            if entry is None:
                if should_write:
                    cap = max(256, S + 64)
                    if ltype == "sliding_attention" and S > self.sliding_window:
                        k_store = k[:, :, -self.sliding_window :, :]
                        v_store = v[:, :, -self.sliding_window :, :]
                        slen = self.sliding_window
                    else:
                        k_store, v_store, slen = k, v, S
                    cap = max(cap, slen)
                    kb = torch.empty((B, self.num_kv_heads, cap, self.head_dim), dtype=torch.float32)
                    vb = torch.empty((B, self.num_kv_heads, cap, self.head_dim), dtype=torch.float32)
                    kb[:, :, :slen, :] = k_store
                    vb[:, :, :slen, :] = v_store
                    kv_cache[key_id] = [kb, vb, slen]
                k_full, v_full = k, v
            else:
                kb, vb, prev_len = entry
                new_len = prev_len + S
                if new_len > kb.shape[2]:
                    new_cap = max(new_len + 64, kb.shape[2] * 2)
                    kb_new = torch.empty((B, self.num_kv_heads, new_cap, self.head_dim), dtype=torch.float32)
                    vb_new = torch.empty((B, self.num_kv_heads, new_cap, self.head_dim), dtype=torch.float32)
                    kb_new[:, :, :prev_len, :] = kb[:, :, :prev_len, :]
                    vb_new[:, :, :prev_len, :] = vb[:, :, :prev_len, :]
                    kb, vb = kb_new, vb_new
                    entry[0], entry[1] = kb, vb
                kb[:, :, prev_len:new_len, :] = k
                vb[:, :, prev_len:new_len, :] = v
                k_full = kb[:, :, :new_len, :]
                v_full = vb[:, :, :new_len, :]
                if should_write:
                    if ltype == "sliding_attention" and new_len > self.sliding_window:
                        # Compact sliding window in-place when it grows past 2x window
                        if new_len >= self.sliding_window * 2:
                            sw = self.sliding_window
                            kb[:, :, :sw, :] = kb[:, :, new_len - sw : new_len, :].clone()
                            vb[:, :, :sw, :] = vb[:, :, new_len - sw : new_len, :].clone()
                            entry[2] = sw
                        else:
                            entry[2] = new_len
                    else:
                        entry[2] = new_len
                # Slice sliding window view for current attention if longer than window
                if ltype == "sliding_attention" and k_full.shape[2] > self.sliding_window and S == 1:
                    k_full = k_full[:, :, -self.sliding_window :, :]
                    v_full = v_full[:, :, -self.sliding_window :, :]
        else:
            k_full, v_full = k, v

        # Zero-copy GQA Attention in FP32 (no repeat_interleave!)
        S_q, S_k = q.shape[2], k_full.shape[2]
        qg = q.view(B, self.num_kv_heads, self.num_kv_groups, S_q, self.head_dim)
        scores = torch.matmul(qg, k_full.unsqueeze(2).transpose(-2, -1)) * self.attn_scaling
        if S_q > 1:
            q_pos = torch.arange(S_k - S_q, S_k).unsqueeze(1)
            k_pos = torch.arange(S_k).unsqueeze(0)
            mask = (k_pos > q_pos)
            if ltype == "sliding_attention":
                mask = mask | ((q_pos - k_pos) >= self.sliding_window)
            mask_5d = mask.view(1, 1, 1, S_q, S_k)
            if start_pos is not None:
                pad_mask = (k_pos.view(1, 1, 1, 1, S_k) < start_pos.view(B, 1, 1, 1, 1))
                diag = (k_pos == q_pos).view(1, 1, 1, S_q, S_k)
                mask_5d = mask_5d | (pad_mask & ~diag)
            scores = scores.masked_fill(mask_5d, float("-inf"))
        elif start_pos is not None:
            k_pos = torch.arange(S_k).view(1, 1, 1, 1, S_k)
            scores = scores.masked_fill(k_pos < start_pos.view(B, 1, 1, 1, 1), float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_w, v_full.unsqueeze(2)).view(B, self.num_heads, S_q, self.head_dim)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)

        # Output gate + sub-norm + o_proj
        attn_out = _l2_norm_f32(attn_out * torch.sigmoid(g.float() * gate_scale))
        attn_out = _l2_norm_f32(self.store.linear(attn_out, self._layer_o_names[layer_idx], act_mode=0, use_npu=npu))
        if active_hooks is not None:
            attn_out = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "attn_out"), attn_out.to(torch.bfloat16)).float()

        # nGPT hypersphere interpolation + Pre-MLP L2Norm
        h_f = _l2_norm_f32(h_f + attn_rate * (attn_out - h_f))
        if active_hooks is not None:
            h_f = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "resid_mid"), h_f.to(torch.bfloat16)).float()

        # Fused Gate+Up NPU projection (1 XRT launch on mm_rtm2_glu!)
        gate_bf, up_bf = self.store.linear_multi(h_f, self._layer_gu_names[layer_idx], use_npu=npu)
        mlp_in = _l2_norm_f32(F.silu(gate_bf.float() * suv_gate) * (up_bf.float() * suv_up))
        mlp_out = _l2_norm_f32(self.store.linear(mlp_in, self._layer_down_names[layer_idx], act_mode=0, use_npu=npu))
        if active_hooks is not None:
            mlp_out = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "mlp_out"), mlp_out.to(torch.bfloat16)).float()

        h_f = h_f + mlp_rate * (mlp_out - h_f)
        if active_hooks is not None:
            h_f = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "resid_post"), h_f.to(torch.bfloat16)).float()
        return h_f

    @torch.no_grad()
    def run_input_block(
        self,
        input_ids: torch.Tensor,
        hooks: Optional[DeliHookBus] = None,
        use_npu: Optional[bool] = None,
    ) -> DoryInputCheckpoint:
        """Run ONLY Dory's 8-layer Input block and return a reusable deli-slice checkpoint."""
        B, S = input_ids.shape
        rope_cache = self._get_rope(S, 0)
        h = self.store.embed(input_ids).float()
        for idx in range(self.n_input):
            h = self._run_layer(h, idx, "input", -1, rope_cache, None, hooks, use_npu=use_npu)
        return DoryInputCheckpoint(h_in=h, input_hidden_states=_l2_norm_f32(h), seq_len=S)

    @torch.no_grad()
    def forward_from_input_checkpoint(
        self,
        ckpt: DoryInputCheckpoint,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        last_token_logits_only: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        """Replay ONLY Dory's Recurrent + Output blocks from a cached Input checkpoint."""
        loops = self.default_loops if n_loops is None else n_loops
        rope_cache = self._get_rope(ckpt.seq_len, 0)
        h = ckpt.h_in.float().clone()
        inp_h = ckpt.input_hidden_states.float()
        r_start = self.n_input
        r_end = r_start + self.n_recurrent

        for loop_idx in range(loops):
            h = _l2_norm_f32(h) + inp_h
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()
            for idx in range(r_start, r_end):
                h = self._run_layer(h, idx, "recurrent", loop_idx, rope_cache, None, hooks, use_npu=use_npu)
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()

        for idx in range(r_end, self.num_layers):
            h = self._run_layer(h, idx, "output", -1, rope_cache, None, hooks, use_npu=use_npu)

        h = _l2_norm_f32(h)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h.to(torch.bfloat16)).float()

        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        logits = self.store.lm_head(h_for_head, use_npu=npu)
        return logits * self._logit_scale_f32

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        kv_cache: Optional[Dict[Tuple[int, int], list]] = None,
        pos_offset: int = 0,
        kv_mode: str = "per_loop",
        last_token_logits_only: bool = True,
        use_npu: Optional[bool] = None,
        position_ids: Optional[torch.Tensor] = None,
        start_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full Dory forward pass (prefill or decode step) with elastic loop count and deli-slice hooks."""
        B, S = input_ids.shape
        loops = self.default_loops if n_loops is None else n_loops
        if position_ids is not None:
            raw_r = self._get_rope_positions(position_ids)
            rope_cache = {lt: (c.unsqueeze(1), s.unsqueeze(1)) for lt, (c, s) in raw_r.items()}
        else:
            rope_cache = self._get_rope(S, pos_offset)
        h = self.store.embed(input_ids).float()

        r_start = self.n_input
        r_end = r_start + self.n_recurrent

        for idx in range(r_start):
            h = self._run_layer(
                h, idx, "input", -1, rope_cache, kv_cache, hooks,
                kv_mode=kv_mode, use_npu=use_npu, start_pos=start_pos,
            )

        input_hidden_states = _l2_norm_f32(h)
        for loop_idx in range(loops):
            h = _l2_norm_f32(h) + input_hidden_states
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()
            is_last = loop_idx == (loops - 1)
            for idx in range(r_start, r_end):
                h = self._run_layer(
                    h, idx, "recurrent", loop_idx, rope_cache, kv_cache, hooks,
                    kv_mode=kv_mode, is_last_loop=is_last, use_npu=use_npu, start_pos=start_pos,
                )
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()

        for idx in range(r_end, self.num_layers):
            h = self._run_layer(
                h, idx, "output", -1, rope_cache, kv_cache, hooks,
                kv_mode=kv_mode, use_npu=use_npu, start_pos=start_pos,
            )

        h = _l2_norm_f32(h)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h.to(torch.bfloat16)).float()

        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        logits = self.store.lm_head(h_for_head, use_npu=npu)
        return logits * self._logit_scale_f32

    @torch.no_grad()
    def forward_decode_step_topk(
        self,
        token_ids: torch.Tensor,           # [B] or [B, 1]
        kv_cache: Dict[Tuple[int, int], list],
        write_pos: torch.Tensor,           # [B] int32 KV write index
        start_pos: torch.Tensor,           # [B] int32 first valid attended KV index
        rope_pos: torch.Tensor,            # [B] long RoPE position per stream
        n_loops: Optional[int] = None,
        kv_mode: str = "last_loop",
        top_k: int = 1,
        hooks: Optional[DeliHookBus] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Ultra-fast batched C++ AVX2 + XDNA2 mm_rtm2_glu decode step for Dory -> (vals [B, top_k], ids [B, top_k])."""
        ids_2d = token_ids.reshape(-1, 1)
        B = ids_2d.shape[0]
        H = self.hidden_size
        loops = self.default_loops if n_loops is None else n_loops
        b_eng = self.store.backend
        assert b_eng is not None and self.store._use_rtm2, "forward_decode_step_topk requires mm_rtm2_glu backend"

        rope_2d = self._get_rope_positions(rope_pos)  # {lt: (cos [B,D], sin [B,D])}
        wpos_i32 = write_pos.to(torch.int32).contiguous()
        spos_base = start_pos.to(torch.int32).contiguous()
        spos_slide = torch.maximum(spos_base, (wpos_i32 - self.sliding_window + 1).clamp_min(0)).contiguous()
        need_len = int(wpos_i32.max().item()) + 1

        h_f = self.store.embed(ids_2d).float().reshape(B, H).contiguous()
        h_bf = torch.empty((B, H), dtype=torch.bfloat16)
        attn_bf = torch.empty((B, self.num_heads * self.head_dim), dtype=torch.bfloat16)
        mlp_in_bf = torch.empty((B, self.intermediate_size), dtype=torch.bfloat16)
        active_hooks = None if self.fast_mode else hooks

        def _run_layer_fast(li: int, stage: str, loop_idx: int, is_last: bool) -> None:
            nonlocal h_f
            ltype = self.layer_types[li]
            cos2d, sin2d = rope_2d[ltype]
            _, gate_scale, attn_rate, suv_gate, suv_up, mlp_rate = self._layer_consts[li]

            b_eng.l2norm_f32_to_bf16(h_f, h_bf, inplace_f32=True)
            if active_hooks is not None:
                h_f = active_hooks.emit(SliceSite(stage, li, loop_idx, "resid_pre"), h_bf.view(B, 1, H)).float().reshape(B, H).contiguous()
                h_bf.copy_(h_f.to(torch.bfloat16))

            qkvg_cat, slices = self.store.linear_fused_raw(h_bf, self._layer_qkvg_names[li])
            k_off = slices[0][1]
            v_off = k_off + slices[1][1]
            g_off = v_off + slices[2][1]

            cache_loop = 0 if (stage != "recurrent" or kv_mode == "last_loop") else loop_idx
            key_id = (li, cache_loop)
            should_write = (kv_mode != "last_loop" or is_last or stage != "recurrent")
            kb, vb = ensure_kv_capacity(kv_cache, key_id, B, self.num_kv_heads, self.head_dim, need_len)
            if should_write:
                kv_cache[key_id][2] = max(kv_cache[key_id][2], need_len)

            eff_spos = spos_slide if ltype == "sliding_attention" else spos_base
            b_eng.fused_gqa_decode(
                qkvg_cat, k_off, v_off, self.num_heads, self.num_kv_heads, self.head_dim,
                cos2d, sin2d, kb, vb, wpos_i32, eff_spos, should_write, self.attn_scaling, attn_bf,
                q_scale=self._layer_q_scale_flat[li], l2_norm_qk=True,
                g_col_offset=g_off, gate_scale=gate_scale,
            )
            o_bf = self.store.linear(attn_bf, self._layer_o_names[li], act_mode=0, use_npu=True)
            if active_hooks is not None:
                o_bf = active_hooks.emit(SliceSite(stage, li, loop_idx, "attn_out"), o_bf.view(B, 1, H)).reshape(B, H).contiguous()
            b_eng.dory_interp_l2norm(h_f, o_bf, attn_rate, h_bf, norm_next=True)
            if active_hooks is not None:
                h_f = active_hooks.emit(SliceSite(stage, li, loop_idx, "resid_mid"), h_bf.view(B, 1, H)).float().reshape(B, H).contiguous()
                h_bf.copy_(h_f.to(torch.bfloat16))

            gu_cat, gu_slices = self.store.linear_fused_raw(h_bf, self._layer_gu_names[li])
            b_eng.dory_silu_l2norm(mlp_in_bf, gu_cat, gu_slices[0][1], suv_gate, suv_up)
            mlp_bf = self.store.linear(mlp_in_bf, self._layer_down_names[li], act_mode=0, use_npu=True)
            if active_hooks is not None:
                mlp_bf = active_hooks.emit(SliceSite(stage, li, loop_idx, "mlp_out"), mlp_bf.view(B, 1, H)).reshape(B, H).contiguous()
            b_eng.dory_interp_l2norm(h_f, mlp_bf, mlp_rate, None, norm_next=False)
            if active_hooks is not None:
                h_f = active_hooks.emit(SliceSite(stage, li, loop_idx, "resid_post"), h_f.view(B, 1, H).to(torch.bfloat16)).float().reshape(B, H).contiguous()

        r_start = self.n_input
        r_end = r_start + self.n_recurrent

        for idx in range(r_start):
            _run_layer_fast(idx, "input", -1, True)

        input_hidden_states = _l2_norm_f32(h_f)
        for loop_idx in range(loops):
            b_eng.l2norm_f32_to_bf16(h_f, None, inplace_f32=True)
            h_f.add_(input_hidden_states)
            if active_hooks is not None:
                h_f = active_hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h_f.view(B, 1, H).to(torch.bfloat16)).float().reshape(B, H).contiguous()
            is_last = loop_idx == (loops - 1)
            for idx in range(r_start, r_end):
                _run_layer_fast(idx, "recurrent", loop_idx, is_last)
            if active_hooks is not None:
                h_f = active_hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h_f.view(B, 1, H).to(torch.bfloat16)).float().reshape(B, H).contiguous()

        for idx in range(r_end, self.num_layers):
            _run_layer_fast(idx, "output", -1, True)

        b_eng.l2norm_f32_to_bf16(h_f, h_bf, inplace_f32=True)
        if active_hooks is not None:
            h_bf = active_hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h_bf.view(B, 1, H)).reshape(B, H).contiguous()

        if self._logit_scale_f32.numel() == 1:
            return self.store.lm_head_topk(h_bf, top_k=top_k, logit_scale=float(self._logit_scale_f32.item()), use_npu=True)
        return self.store.lm_head_topk(h_bf, top_k=top_k, logit_scale_vec=self._logit_scale_f32, use_npu=True)

    @torch.no_grad()
    def generate_batched(
        self,
        prompts_ids: List[List[int]],
        max_new_tokens: int = 32,
        n_loops: Optional[int] = None,
        kv_mode: str = "last_loop",
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.95,
        pad_token_id: int = 0,
        eos_token_ids: Optional[set[int]] = None,
        hooks: Optional[DeliHookBus] = None,
        seed: Optional[int] = None,
        prefix_shared: bool = False,
    ) -> Tuple[List[List[int]], Dict[str, float]]:
        """High-throughput batched NPU generation (B=1..512) for Dory 1.0-4B (distinct prompts or prefix-shared rollouts)."""
        import time

        B = len(prompts_ids)
        assert B > 0
        loops = self.default_loops if n_loops is None else n_loops
        eff_k = 1 if temperature <= 0.0 else max(1, min(int(top_k), 64))
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)

        t_p0 = time.perf_counter()
        if prefix_shared:
            p0 = prompts_ids[0]
            S = len(p0)
            kv1: Dict[Tuple[int, int], list] = {}
            logits1 = self.forward(
                torch.tensor([p0], dtype=torch.long), n_loops=loops, hooks=hooks,
                kv_cache=kv1, pos_offset=0, kv_mode=kv_mode, last_token_logits_only=True,
            )[:, -1, :]
            tv = torch.topk(logits1, k=eff_k, dim=-1)
            vals0 = tv.values.float().expand(B, eff_k).contiguous()
            ids0 = tv.indices.to(torch.int32).expand(B, eff_k).contiguous()
            kv = expand_prefix_kv_cache(kv1, B, max_new_tokens)
            start_pos = torch.zeros((B,), dtype=torch.int32)
            write_pos = torch.full((B,), S, dtype=torch.int32)
            rope_pos = torch.full((B,), S, dtype=torch.long)
            prompt_tokens_total = S
        else:
            input_ids, start_pos, seq_lens = left_pad_prompts(prompts_ids, pad_token_id=pad_token_id)
            S = input_ids.shape[1]
            pos_grid = (torch.arange(S).unsqueeze(0) - start_pos.to(torch.long).unsqueeze(1)).clamp_min(0)
            kv: Dict[Tuple[int, int], list] = {}
            logits_pf = self.forward(
                input_ids, n_loops=loops, hooks=hooks, kv_cache=kv, kv_mode=kv_mode,
                last_token_logits_only=True, position_ids=pos_grid, start_pos=start_pos,
            )[:, -1, :]
            tv = torch.topk(logits_pf, k=eff_k, dim=-1)
            vals0, ids0 = tv.values.float(), tv.indices.to(torch.int32)
            write_pos = torch.full((B,), S, dtype=torch.int32)
            rope_pos = seq_lens.to(torch.long)
            prompt_tokens_total = int(seq_lens.sum().item())
        t_pf = time.perf_counter() - t_p0

        next_tok = sample_from_topk(vals0, ids0, temperature=temperature, top_p=top_p, generator=gen)
        out_tokens = torch.empty((B, max_new_tokens), dtype=torch.long)
        out_tokens[:, 0] = next_tok
        finished = torch.zeros((B,), dtype=torch.bool)
        if eos_token_ids:
            for e in eos_token_ids:
                finished |= (next_tok == e)

        t_d0 = time.perf_counter()
        steps_run = 1
        for step in range(1, max_new_tokens):
            if eos_token_ids and bool(finished.all()):
                break
            vals, ids = self.forward_decode_step_topk(
                next_tok, kv, write_pos, start_pos, rope_pos,
                n_loops=loops, kv_mode=kv_mode, top_k=eff_k, hooks=hooks,
            )
            next_tok = sample_from_topk(vals, ids, temperature=temperature, top_p=top_p, generator=gen)
            if eos_token_ids:
                next_tok = torch.where(finished, torch.full_like(next_tok, pad_token_id), next_tok)
                for e in eos_token_ids:
                    finished |= (next_tok == e)
            out_tokens[:, step] = next_tok
            write_pos += 1
            rope_pos += 1
            steps_run += 1
        t_dec = time.perf_counter() - t_d0

        decoded_steps = max(steps_run - 1, 0)
        stats = {
            "batch_size": B,
            "prompt_tokens_total": prompt_tokens_total,
            "decode_tokens_total": B * decoded_steps,
            "prefill_s": t_pf,
            "decode_s": t_dec,
            "prefill_tps": prompt_tokens_total / max(t_pf, 1e-6),
            "decode_tps_aggregate": (B * decoded_steps) / max(t_dec, 1e-6) if decoded_steps > 0 else 0.0,
            "decode_tps_per_stream": decoded_steps / max(t_dec, 1e-6) if decoded_steps > 0 else 0.0,
            "ms_per_step": (t_dec / max(decoded_steps, 1)) * 1e3,
        }
        return out_tokens[:, :steps_run].tolist(), stats

    @torch.no_grad()
    def forward_output_block_only(
        self,
        h_after_loops: torch.Tensor,
        hooks: Optional[DeliHookBus] = None,
        last_token_logits_only: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        """Deli-slice replay of ONLY Dory's 8-layer Output (Coda) block + lm_head (~5x faster!)."""
        B, S, _ = h_after_loops.shape
        rope_cache = self._get_rope(S, 0)
        h = h_after_loops.float().clone()
        r_end = self.n_input + self.n_recurrent
        for idx in range(r_end, self.num_layers):
            h = self._run_layer(h, idx, "output", -1, rope_cache, None, hooks, use_npu=use_npu)
        h = _l2_norm_f32(h)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h.to(torch.bfloat16)).float()
        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        logits = self.store.lm_head(h_for_head, use_npu=npu)
        return logits * self._logit_scale_f32

    @torch.no_grad()
    def project_to_logits(self, h: torch.Tensor, use_npu: Optional[bool] = None) -> torch.Tensor:
        """Direct logit-lens projection of any intermediate residual state h -> FP32 logits."""
        npu = self.use_npu if use_npu is None else use_npu
        h_n = _l2_norm(h)
        logits = self.store.lm_head(h_n, use_npu=npu)
        return logits * (self.store.scalars["lm_head.logit_scale"] * self.logit_scale_factor)

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        n_loops: Optional[int] = None,
        eos_token_ids: Optional[set[int]] = None,
        kv_mode: str = "per_loop",
    ) -> List[int]:
        kv: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        logits = self.forward(input_ids, n_loops=n_loops, kv_cache=kv, pos_offset=0, kv_mode=kv_mode)
        next_tok = int(logits[0, -1].argmax().item())
        generated = [next_tok]
        pos = input_ids.shape[1]
        for _ in range(max_new_tokens - 1):
            if eos_token_ids and next_tok in eos_token_ids:
                break
            tok_t = torch.tensor([[next_tok]], dtype=torch.long)
            logits = self.forward(tok_t, n_loops=n_loops, kv_cache=kv, pos_offset=pos, kv_mode=kv_mode)
            next_tok = int(logits[0, -1].argmax().item())
            generated.append(next_tok)
            pos += 1
        return generated

    def close(self) -> None:
        self.store.close()
