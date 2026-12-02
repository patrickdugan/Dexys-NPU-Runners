"""ANE-Inspired Deli-Sliced AMD XDNA2 NPU Runner for Nanbeige4.2-3B (Looped Transformer)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.weights import DeliWeightStore
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps) * weight.float()
    return y.to(dtype=x.dtype)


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
class NanbeigeLoopCheckpoint:
    """Cached output after loop 0 (22 layers + norm) for 2x faster loop-1 BPD replays."""
    h_after_loop0: torch.Tensor
    seq_len: int


class NanbeigeNPURunner:
    """Deli-sliced AMD XDNA2 NPU runner for Nanbeige4.2-3B (22 physical layers x num_loops)."""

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
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.num_heads))
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.rope_theta = float(cfg.get("rope_theta", 70_000_000.0))
        self.default_loops = int(cfg.get("num_loops", 2))
        self.skip_loop_final_norm = bool(cfg.get("skip_loop_final_norm", False))
        self.attn_scaling = self.head_dim ** -0.5

    def _run_layer(
        self,
        h: torch.Tensor,
        layer_idx: int,
        loop_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]],
        hooks: Optional[DeliHookBus],
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        B, S, H = h.shape
        sc = self.store.scalars
        pfx = f"model.layers.{layer_idx}"

        if active_hooks is not None:
            h = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "resid_pre"), h)

        residual = h
        h_norm = _rms_norm(h, sc[f"{pfx}.input_layernorm.weight"], self.rms_eps)

        # Fused single-input NPU projections for Q, K, V
        q, k, v = self.store.linear_multi(
            h_norm,
            [
                f"{pfx}.self_attn.q_proj.weight",
                f"{pfx}.self_attn.k_proj.weight",
                f"{pfx}.self_attn.v_proj.weight",
            ],
            use_npu=npu,
        )

        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos_b = cos.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
        sin_b = sin.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
        q = (q * cos_b) + (_rotate_half(q) * sin_b)
        k = (k * cos_b) + (_rotate_half(k) * sin_b)

        if kv_cache is not None:
            key_id = (layer_idx, loop_idx)
            if key_id in kv_cache:
                pk, pv = kv_cache[key_id]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            kv_cache[key_id] = (k, v)

        k_rep = k.repeat_interleave(self.num_kv_groups, dim=1).float()
        v_rep = v.repeat_interleave(self.num_kv_groups, dim=1).float()
        qf = q.float()
        S_q, S_k = qf.shape[2], k_rep.shape[2]
        scores = torch.matmul(qf, k_rep.transpose(-2, -1)) * self.attn_scaling
        if S_q > 1:
            q_pos = torch.arange(S_k - S_q, S_k).unsqueeze(1)
            k_pos = torch.arange(S_k).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_w, v_rep).transpose(1, 2).contiguous().reshape(B, S, self.num_heads * self.head_dim)

        # o_proj
        attn_out = self.store.linear(attn_out.to(torch.bfloat16), f"{pfx}.self_attn.o_proj.weight", act_mode=0, use_npu=npu)
        if active_hooks is not None:
            attn_out = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "attn_out"), attn_out)
        h = (residual.float() + attn_out.float()).to(torch.bfloat16)

        if active_hooks is not None:
            h = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "resid_mid"), h)

        residual = h
        h_norm = _rms_norm(h, sc[f"{pfx}.post_attention_layernorm.weight"], self.rms_eps)
        # Fused single-input NPU projections for gate (with on-NPU SiLU act_mode=2) & up!
        gate, up = self.store.linear_multi(
            h_norm,
            [f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight"],
            act_modes=[2, 0],
            use_npu=npu,
        )
        mlp_in = (gate.float() * up.float()).to(torch.bfloat16)
        mlp_out = self.store.linear(mlp_in, f"{pfx}.mlp.down_proj.weight", act_mode=0, use_npu=npu)
        if active_hooks is not None:
            mlp_out = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "mlp_out"), mlp_out)
        h = (residual.float() + mlp_out.float()).to(torch.bfloat16)

        if active_hooks is not None:
            h = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "resid_post"), h)
        return h

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        kv_cache: Optional[Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
        last_token_logits_only: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        loops = self.default_loops if n_loops is None else n_loops
        cos, sin = _build_rope(S, self.head_dim, self.rope_theta, offset=pos_offset)
        h = self.store.embed(input_ids)
        norm_w = self.store.scalars["model.norm.weight"]

        for loop_idx in range(loops):
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h)
            for layer_idx in range(self.num_layers):
                h = self._run_layer(h, layer_idx, loop_idx, cos, sin, kv_cache, hooks, use_npu=use_npu)
            if not self.skip_loop_final_norm:
                h = _rms_norm(h, norm_w, self.rms_eps)
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h)

        if self.skip_loop_final_norm:
            h = _rms_norm(h, norm_w, self.rms_eps)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h)

        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        return self.store.lm_head(h_for_head, use_npu=npu)

    @torch.no_grad()
    def run_loop0_checkpoint(
        self,
        input_ids: torch.Tensor,
        hooks: Optional[DeliHookBus] = None,
        use_npu: Optional[bool] = None,
    ) -> NanbeigeLoopCheckpoint:
        """Run loop 0 once and cache its post-norm boundary state for fast loop-1+ interventions."""
        B, S = input_ids.shape
        cos, sin = _build_rope(S, self.head_dim, self.rope_theta, offset=0)
        h = self.store.embed(input_ids)
        for layer_idx in range(self.num_layers):
            h = self._run_layer(h, layer_idx, 0, cos, sin, None, hooks, use_npu=use_npu)
        if not self.skip_loop_final_norm:
            h = _rms_norm(h, self.store.scalars["model.norm.weight"], self.rms_eps)
        return NanbeigeLoopCheckpoint(h_after_loop0=h, seq_len=S)

    @torch.no_grad()
    def forward_from_loop0(
        self,
        ckpt: NanbeigeLoopCheckpoint,
        extra_loops: int = 1,
        hooks: Optional[DeliHookBus] = None,
        last_token_logits_only: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        """Replay loops 1..extra_loops from a cached loop-0 checkpoint (2x faster BPD sweeps)."""
        cos, sin = _build_rope(ckpt.seq_len, self.head_dim, self.rope_theta, offset=0)
        h = ckpt.h_after_loop0.clone()
        norm_w = self.store.scalars["model.norm.weight"]
        for k in range(extra_loops):
            loop_idx = 1 + k
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h)
            for layer_idx in range(self.num_layers):
                h = self._run_layer(h, layer_idx, loop_idx, cos, sin, None, hooks, use_npu=use_npu)
            if not self.skip_loop_final_norm:
                h = _rms_norm(h, norm_w, self.rms_eps)
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h)
        if self.skip_loop_final_norm:
            h = _rms_norm(h, norm_w, self.rms_eps)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h)
        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        return self.store.lm_head(h_for_head, use_npu=npu)

    @torch.no_grad()
    def forward_from_layer(
        self,
        h_in: torch.Tensor,
        start_layer: int,
        loop_idx: int = 1,
        hooks: Optional[DeliHookBus] = None,
        last_token_logits_only: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        """Deli-slice replay of ONLY layers[start_layer..num_layers-1] + final norm + lm_head!"""
        B, S, _ = h_in.shape
        cos, sin = _build_rope(S, self.head_dim, self.rope_theta, offset=0)
        h = h_in.clone()
        for layer_idx in range(start_layer, self.num_layers):
            h = self._run_layer(h, layer_idx, loop_idx, cos, sin, None, hooks, use_npu=use_npu)
        h = _rms_norm(h, self.store.scalars["model.norm.weight"], self.rms_eps)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h)
        h_for_head = h[:, -1:, :] if last_token_logits_only else h
        npu = self.use_npu if use_npu is None else use_npu
        return self.store.lm_head(h_for_head, use_npu=npu)

    @torch.no_grad()
    def project_to_logits(self, h: torch.Tensor, use_npu: Optional[bool] = None) -> torch.Tensor:
        """Direct logit-lens projection of any intermediate residual state h -> FP32 logits."""
        npu = self.use_npu if use_npu is None else use_npu
        h_n = _rms_norm(h, self.store.scalars["model.norm.weight"], self.rms_eps)
        return self.store.lm_head(h_n, use_npu=npu)

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        n_loops: Optional[int] = None,
        eos_token_ids: Optional[set[int]] = None,
    ) -> List[int]:
        kv: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        logits = self.forward(input_ids, n_loops=n_loops, kv_cache=kv, pos_offset=0)
        next_tok = int(logits[0, -1].argmax().item())
        generated = [next_tok]
        pos = input_ids.shape[1]
        for _ in range(max_new_tokens - 1):
            if eos_token_ids and next_tok in eos_token_ids:
                break
            tok_t = torch.tensor([[next_tok]], dtype=torch.long)
            logits = self.forward(tok_t, n_loops=n_loops, kv_cache=kv, pos_offset=pos)
            next_tok = int(logits[0, -1].argmax().item())
            generated.append(next_tok)
            pos += 1
        return generated

    def close(self) -> None:
        self.store.close()
