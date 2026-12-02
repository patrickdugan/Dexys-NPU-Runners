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

        # Precompute exact nGPT scale constants (matching transformers DoryAttention/DoryMLP/DoryDecoderLayer/DoryLMHead)
        self.sqk_scale = (self.head_dim ** 0.5) / self.init_range
        self.s_gate_scale = (self.hidden_size ** 0.25) / self.init_range
        self.suv_scale = self.hidden_size ** 0.5
        self.lambda_scale = self.ngpt_alpha_init / self.init_range
        self.logit_scale_factor = 1.0 / self.init_range
        self.attn_scaling = self.head_dim ** -0.5

    def _run_layer(
        self,
        h: torch.Tensor,
        layer_idx: int,
        stage: str,
        loop_idx: int,
        rope_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        kv_cache: Optional[Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]],
        hooks: Optional[DeliHookBus],
        kv_mode: str = "per_loop",
        is_last_loop: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        B, S, H = h.shape
        sc = self.store.scalars
        pfx = f"model.layers.{layer_idx}"
        ltype = self.layer_types[layer_idx]
        cos, sin = rope_cache[ltype]

        # Pre-attention L2Norm
        h = _l2_norm(h)
        if active_hooks is not None:
            h = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "resid_pre"), h)

        # 4 NPU projections for Attention (fused single-input sync in non-mechinterp fast mode)
        q, k, v, g = self.store.linear_multi(
            h,
            [
                f"{pfx}.self_attn.q_proj.weight",
                f"{pfx}.self_attn.k_proj.weight",
                f"{pfx}.self_attn.v_proj.weight",
                f"{pfx}.self_attn.gate_proj.weight",
            ],
            use_npu=npu,
        )

        q = _l2_norm(q.view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)  # [B, Hq, S, D]
        k = _l2_norm(k.view(B, S, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE
        cos_b = cos.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
        sin_b = sin.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
        q = (q * cos_b) + (_rotate_half(q) * sin_b)
        k = (k * cos_b) + (_rotate_half(k) * sin_b)

        # nGPT sqk scaling on queries
        sqk = sc[f"{pfx}.self_attn.sqk"]
        q_scale = (sqk * self.sqk_scale).square().view(1, self.num_heads, 1, self.head_dim)
        q = (q.float() * q_scale).to(dtype=torch.bfloat16)

        # KV cache handling (supports both per_loop and last_loop!)
        if kv_cache is not None:
            cache_loop = 0 if (stage != "recurrent" or kv_mode == "last_loop") else loop_idx
            key_id = (layer_idx, cache_loop)
            if key_id in kv_cache:
                past_k, past_v = kv_cache[key_id]
                k_full = torch.cat([past_k, k], dim=2)
                v_full = torch.cat([past_v, v], dim=2)
            else:
                k_full, v_full = k, v
            # Use full [past + current] K/V for attention so S_k >= S_q always holds;
            # only trim the stored cache to sliding_window for subsequent steps.
            if kv_mode != "last_loop" or is_last_loop or stage != "recurrent":
                if ltype == "sliding_attention" and k_full.shape[2] > self.sliding_window:
                    kv_cache[key_id] = (
                        k_full[:, :, -self.sliding_window :, :],
                        v_full[:, :, -self.sliding_window :, :],
                    )
                else:
                    kv_cache[key_id] = (k_full, v_full)
            k, v = k_full, v_full

        # GQA Causal / Sliding-Window Attention on host FP32 (tiny vs GEMMs, exact!)
        k_rep = k.repeat_interleave(self.num_kv_groups, dim=1).float()
        v_rep = v.repeat_interleave(self.num_kv_groups, dim=1).float()
        qf = q.float()
        S_q, S_k = qf.shape[2], k_rep.shape[2]
        scores = torch.matmul(qf, k_rep.transpose(-2, -1)) * self.attn_scaling
        if S_q > 1:
            q_pos = torch.arange(S_k - S_q, S_k).unsqueeze(1)
            k_pos = torch.arange(S_k).unsqueeze(0)
            mask = k_pos > q_pos
            if ltype == "sliding_attention":
                mask = mask | ((q_pos - k_pos) >= self.sliding_window)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_w, v_rep).transpose(1, 2).contiguous().reshape(B, S, self.num_heads * self.head_dim)

        # Output gate + sub-norm + o_proj deli-slice
        s_gate = sc[f"{pfx}.self_attn.s_gate"]
        gate_mult = torch.sigmoid(g.float() * (s_gate * self.s_gate_scale).square())
        attn_out = _l2_norm((attn_out * gate_mult).to(torch.bfloat16))
        attn_out = self.store.linear(attn_out, f"{pfx}.self_attn.o_proj.weight", act_mode=0, use_npu=npu)
        attn_out = _l2_norm(attn_out)
        if active_hooks is not None:
            attn_out = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "attn_out"), attn_out)

        # nGPT hypersphere interpolation
        attn_rate = (sc[f"{pfx}.lambda_1"] * self.lambda_scale).abs()
        h = (h.float() + attn_rate * (attn_out.float() - h.float())).to(torch.bfloat16)

        # Pre-MLP L2Norm
        h = _l2_norm(h)
        if active_hooks is not None:
            h = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "resid_mid"), h)

        # Fused single-input NPU projections for MLP gate & up (note suv_gate applied BEFORE SiLU!)
        gate_bf, up_bf = self.store.linear_multi(
            h,
            [f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight"],
            use_npu=npu,
        )
        gate = gate_bf.float() * (sc[f"{pfx}.mlp.suv_gate"] * self.suv_scale)
        up = up_bf.float() * (sc[f"{pfx}.mlp.suv_up"] * self.suv_scale)
        mlp_in = _l2_norm((F.silu(gate) * up).to(torch.bfloat16))
        mlp_out = self.store.linear(mlp_in, f"{pfx}.mlp.down_proj.weight", act_mode=0, use_npu=npu)
        mlp_out = _l2_norm(mlp_out)
        if active_hooks is not None:
            mlp_out = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "mlp_out"), mlp_out)

        mlp_rate = (sc[f"{pfx}.lambda_2"] * self.lambda_scale).abs()
        h = (h.float() + mlp_rate * (mlp_out.float() - h.float())).to(torch.bfloat16)

        if active_hooks is not None:
            h = active_hooks.emit(SliceSite(stage, layer_idx, loop_idx, "resid_post"), h)
        return h

    @torch.no_grad()
    def run_input_block(
        self,
        input_ids: torch.Tensor,
        hooks: Optional[DeliHookBus] = None,
        use_npu: Optional[bool] = None,
    ) -> DoryInputCheckpoint:
        """Run ONLY Dory's 8-layer Input block and return a reusable deli-slice checkpoint."""
        B, S = input_ids.shape
        rope_cache = {lt: _build_rope(S, self.head_dim, th, offset=0) for lt, th in self.rope_thetas.items()}
        h = self.store.embed(input_ids)
        for idx in range(self.n_input):
            h = self._run_layer(h, idx, "input", -1, rope_cache, None, hooks, use_npu=use_npu)
        return DoryInputCheckpoint(h_in=h, input_hidden_states=_l2_norm(h), seq_len=S)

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
        rope_cache = {lt: _build_rope(ckpt.seq_len, self.head_dim, th, offset=0) for lt, th in self.rope_thetas.items()}
        h = ckpt.h_in.clone()
        inp_h = ckpt.input_hidden_states
        r_start = self.n_input
        r_end = r_start + self.n_recurrent

        for loop_idx in range(loops):
            h = (_l2_norm(h).float() + inp_h.float()).to(torch.bfloat16)
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h)
            for idx in range(r_start, r_end):
                h = self._run_layer(h, idx, "recurrent", loop_idx, rope_cache, None, hooks, use_npu=use_npu)
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h)

        for idx in range(r_end, self.num_layers):
            h = self._run_layer(h, idx, "output", -1, rope_cache, None, hooks, use_npu=use_npu)

        h = _l2_norm(h)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h)

        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        logits = self.store.lm_head(h_for_head, use_npu=npu)
        logits = logits * (self.store.scalars["lm_head.logit_scale"] * self.logit_scale_factor)
        return logits

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        kv_cache: Optional[Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
        kv_mode: str = "per_loop",
        last_token_logits_only: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        """Full Dory forward pass (prefill or decode step) with elastic loop count and deli-slice hooks."""
        B, S = input_ids.shape
        loops = self.default_loops if n_loops is None else n_loops
        rope_cache = {lt: _build_rope(S, self.head_dim, th, offset=pos_offset) for lt, th in self.rope_thetas.items()}
        h = self.store.embed(input_ids)

        r_start = self.n_input
        r_end = r_start + self.n_recurrent

        for idx in range(r_start):
            h = self._run_layer(h, idx, "input", -1, rope_cache, kv_cache, hooks, kv_mode=kv_mode, use_npu=use_npu)

        input_hidden_states = _l2_norm(h)
        for loop_idx in range(loops):
            h = (_l2_norm(h).float() + input_hidden_states.float()).to(torch.bfloat16)
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h)
            is_last = loop_idx == (loops - 1)
            for idx in range(r_start, r_end):
                h = self._run_layer(
                    h, idx, "recurrent", loop_idx, rope_cache, kv_cache, hooks,
                    kv_mode=kv_mode, is_last_loop=is_last, use_npu=use_npu,
                )
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h)

        for idx in range(r_end, self.num_layers):
            h = self._run_layer(h, idx, "output", -1, rope_cache, kv_cache, hooks, kv_mode=kv_mode, use_npu=use_npu)

        h = _l2_norm(h)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h)

        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        logits = self.store.lm_head(h_for_head, use_npu=npu)
        logits = logits * (self.store.scalars["lm_head.logit_scale"] * self.logit_scale_factor)
        return logits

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
        rope_cache = {lt: _build_rope(S, self.head_dim, th, offset=0) for lt, th in self.rope_thetas.items()}
        h = h_after_loops.clone()
        r_end = self.n_input + self.n_recurrent
        for idx in range(r_end, self.num_layers):
            h = self._run_layer(h, idx, "output", -1, rope_cache, None, hooks, use_npu=use_npu)
        h = _l2_norm(h)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h)
        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        logits = self.store.lm_head(h_for_head, use_npu=npu)
        return logits * (self.store.scalars["lm_head.logit_scale"] * self.logit_scale_factor)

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
