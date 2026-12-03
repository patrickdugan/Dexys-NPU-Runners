"""ANE-Inspired Deli-Sliced AMD XDNA2 NPU Runner for NVIDIA-Nemotron-Labs-Dory1.0-4B."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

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
        self._logit_scale_f32 = (sc["lm_head.logit_scale"].float() * self.logit_scale_factor)
        self._layer_consts = []
        self._layer_qkvg_names = []
        self._layer_gu_names = []
        self._layer_o_names = []
        self._layer_down_names = []
        for i in range(self.num_layers):
            pfx = f"model.layers.{i}"
            self._layer_consts.append((
                (sc[f"{pfx}.self_attn.sqk"].float() * self.sqk_scale).square().view(1, self.num_heads, 1, self.head_dim),
                (sc[f"{pfx}.self_attn.s_gate"].float() * self.s_gate_scale).square(),
                (sc[f"{pfx}.lambda_1"].float() * self.lambda_scale).abs(),
                (sc[f"{pfx}.mlp.suv_gate"].float() * self.suv_scale),
                (sc[f"{pfx}.mlp.suv_up"].float() * self.suv_scale),
                (sc[f"{pfx}.lambda_2"].float() * self.lambda_scale).abs(),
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
    ) -> torch.Tensor:
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        B, S, H = h.shape
        ltype = self.layer_types[layer_idx]
        cos_b, sin_b = rope_cache[ltype]
        q_scale, gate_scale, attn_rate, suv_gate, suv_up, mlp_rate = self._layer_consts[layer_idx]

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
            mask = k_pos > q_pos
            if ltype == "sliding_attention":
                mask = mask | ((q_pos - k_pos) >= self.sliding_window)
            scores = scores.masked_fill(mask.view(1, 1, 1, S_q, S_k), float("-inf"))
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
    ) -> torch.Tensor:
        """Full Dory forward pass (prefill or decode step) with elastic loop count and deli-slice hooks."""
        B, S = input_ids.shape
        loops = self.default_loops if n_loops is None else n_loops
        rope_cache = self._get_rope(S, pos_offset)
        h = self.store.embed(input_ids).float()

        r_start = self.n_input
        r_end = r_start + self.n_recurrent

        for idx in range(r_start):
            h = self._run_layer(h, idx, "input", -1, rope_cache, kv_cache, hooks, kv_mode=kv_mode, use_npu=use_npu)

        input_hidden_states = _l2_norm_f32(h)
        for loop_idx in range(loops):
            h = _l2_norm_f32(h) + input_hidden_states
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()
            is_last = loop_idx == (loops - 1)
            for idx in range(r_start, r_end):
                h = self._run_layer(
                    h, idx, "recurrent", loop_idx, rope_cache, kv_cache, hooks,
                    kv_mode=kv_mode, is_last_loop=is_last, use_npu=use_npu,
                )
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()

        for idx in range(r_end, self.num_layers):
            h = self._run_layer(h, idx, "output", -1, rope_cache, kv_cache, hooks, kv_mode=kv_mode, use_npu=use_npu)

        h = _l2_norm_f32(h)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h.to(torch.bfloat16)).float()

        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        logits = self.store.lm_head(h_for_head, use_npu=npu)
        return logits * self._logit_scale_f32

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
