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


def _rms_norm_f32(x: torch.Tensor, weight_f32: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x if x.dtype == torch.float32 else x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(var + eps) * weight_f32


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

        sc = self.store.scalars
        self._final_norm_w = sc["model.norm.weight"].float()
        self._layer_norms = []
        self._layer_qkv_names = []
        self._layer_o_names = []
        self._layer_gu_names = []
        self._layer_down_names = []
        for i in range(self.num_layers):
            pfx = f"model.layers.{i}"
            self._layer_norms.append((
                sc[f"{pfx}.input_layernorm.weight"].float(),
                sc[f"{pfx}.post_attention_layernorm.weight"].float(),
            ))
            self._layer_qkv_names.append([
                f"{pfx}.self_attn.q_proj.weight",
                f"{pfx}.self_attn.k_proj.weight",
                f"{pfx}.self_attn.v_proj.weight",
            ])
            self._layer_o_names.append(f"{pfx}.self_attn.o_proj.weight")
            self._layer_gu_names.append((f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight"))
            self._layer_down_names.append(f"{pfx}.mlp.down_proj.weight")

        # Fuse Q+K+V (3->1 XRT launch) and native on-NPU SwiGLU (gate+up -> 1 AIE GLU launch!) on mm_rtm2_glu
        if self.use_npu and self.store._use_rtm2:
            self.store.fuse_projections(self._layer_qkv_names, drop_originals=self.fast_mode)
            for gn, un in self._layer_gu_names:
                self.store.fuse_glu(gn, un, drop_originals=self.fast_mode)

        # Precompute RoPE table up to 4096 positions (grows lazily)
        self._rope_cos, self._rope_sin = _build_rope(4096, self.head_dim, self.rope_theta, offset=0)

    def _get_rope(self, seq_len: int, offset: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need = offset + seq_len
        if need > self._rope_cos.shape[0]:
            new_len = max(need, self._rope_cos.shape[0] * 2)
            self._rope_cos, self._rope_sin = _build_rope(new_len, self.head_dim, self.rope_theta, offset=0)
        return (
            self._rope_cos[offset : need].unsqueeze(0).unsqueeze(0),
            self._rope_sin[offset : need].unsqueeze(0).unsqueeze(0),
        )

    def _run_layer(
        self,
        h: torch.Tensor,
        layer_idx: int,
        loop_idx: int,
        cos_b: torch.Tensor,
        sin_b: torch.Tensor,
        kv_cache: Optional[Dict[Tuple[int, int], list]],
        hooks: Optional[DeliHookBus],
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        B, S, H = h.shape
        in_norm_w, post_norm_w = self._layer_norms[layer_idx]

        h_f = h if h.dtype == torch.float32 else h.float()
        if active_hooks is not None:
            h_f = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "resid_pre"), h_f.to(torch.bfloat16)).float()

        residual = h_f
        h_norm = _rms_norm_f32(h_f, in_norm_w, self.rms_eps)

        # Fused Q+K+V projection (1 XRT launch on mm_rtm2_glu!)
        q, k, v = self.store.linear_multi(h_norm, self._layer_qkv_names[layer_idx], use_npu=npu)

        q = q.float().view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.float().view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.float().view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = (q * cos_b) + (_rotate_half(q) * sin_b)
        k = (k * cos_b) + (_rotate_half(k) * sin_b)

        # Pre-allocated chunked FP32 KV cache (zero torch.cat per token!)
        if kv_cache is not None:
            key_id = (layer_idx, loop_idx)
            entry = kv_cache.get(key_id)
            if entry is None:
                cap = max(256, S + 64)
                kb = torch.empty((B, self.num_kv_heads, cap, self.head_dim), dtype=torch.float32)
                vb = torch.empty((B, self.num_kv_heads, cap, self.head_dim), dtype=torch.float32)
                kb[:, :, :S, :] = k
                vb[:, :, :S, :] = v
                kv_cache[key_id] = [kb, vb, S]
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
                entry[2] = new_len
                k_full = kb[:, :, :new_len, :]
                v_full = vb[:, :, :new_len, :]
        else:
            k_full, v_full = k, v

        # Zero-copy GQA Attention in FP32
        S_q, S_k = q.shape[2], k_full.shape[2]
        qg = q.view(B, self.num_kv_heads, self.num_kv_groups, S_q, self.head_dim)
        scores = torch.matmul(qg, k_full.unsqueeze(2).transpose(-2, -1)) * self.attn_scaling
        if S_q > 1:
            q_pos = torch.arange(S_k - S_q, S_k).unsqueeze(1)
            k_pos = torch.arange(S_k).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos).view(1, 1, 1, S_q, S_k), float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_w, v_full.unsqueeze(2)).view(B, self.num_heads, S_q, self.head_dim)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)

        # o_proj
        attn_out = self.store.linear(attn_out, self._layer_o_names[layer_idx], act_mode=0, use_npu=npu).float()
        if active_hooks is not None:
            attn_out = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "attn_out"), attn_out.to(torch.bfloat16)).float()
        h_f = residual + attn_out

        if active_hooks is not None:
            h_f = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "resid_mid"), h_f.to(torch.bfloat16)).float()

        residual = h_f
        h_norm = _rms_norm_f32(h_f, post_norm_w, self.rms_eps)
        # Native on-NPU fused SwiGLU (silu(gate) * up inside AIE cores, 1 launch, half output sync!)
        gn, un = self._layer_gu_names[layer_idx]
        mlp_in = self.store.linear_glu(h_norm, gn, un, use_npu=npu)
        mlp_out = self.store.linear(mlp_in, self._layer_down_names[layer_idx], act_mode=0, use_npu=npu).float()
        if active_hooks is not None:
            mlp_out = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "mlp_out"), mlp_out.to(torch.bfloat16)).float()
        h_f = residual + mlp_out

        if active_hooks is not None:
            h_f = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "resid_post"), h_f.to(torch.bfloat16)).float()
        return h_f

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
        hooks: Optional[DeliHookBus] = None,
        kv_cache: Optional[Dict[Tuple[int, int], list]] = None,
        pos_offset: int = 0,
        last_token_logits_only: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        loops = self.default_loops if n_loops is None else n_loops
        cos_b, sin_b = self._get_rope(S, pos_offset)
        h = self.store.embed(input_ids).float()
        norm_w = self._final_norm_w

        for loop_idx in range(loops):
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()
            for layer_idx in range(self.num_layers):
                h = self._run_layer(h, layer_idx, loop_idx, cos_b, sin_b, kv_cache, hooks, use_npu=use_npu)
            if not self.skip_loop_final_norm:
                h = _rms_norm_f32(h, norm_w, self.rms_eps)
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()

        if self.skip_loop_final_norm:
            h = _rms_norm_f32(h, norm_w, self.rms_eps)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h.to(torch.bfloat16)).float()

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
        cos_b, sin_b = self._get_rope(S, 0)
        h = self.store.embed(input_ids).float()
        for layer_idx in range(self.num_layers):
            h = self._run_layer(h, layer_idx, 0, cos_b, sin_b, None, hooks, use_npu=use_npu)
        if not self.skip_loop_final_norm:
            h = _rms_norm_f32(h, self._final_norm_w, self.rms_eps)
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
        cos_b, sin_b = self._get_rope(ckpt.seq_len, 0)
        h = ckpt.h_after_loop0.float().clone()
        norm_w = self._final_norm_w
        for k in range(extra_loops):
            loop_idx = 1 + k
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()
            for layer_idx in range(self.num_layers):
                h = self._run_layer(h, layer_idx, loop_idx, cos_b, sin_b, None, hooks, use_npu=use_npu)
            if not self.skip_loop_final_norm:
                h = _rms_norm_f32(h, norm_w, self.rms_eps)
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()
        if self.skip_loop_final_norm:
            h = _rms_norm_f32(h, norm_w, self.rms_eps)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h.to(torch.bfloat16)).float()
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
        cos_b, sin_b = self._get_rope(S, 0)
        h = h_in.float().clone()
        for layer_idx in range(start_layer, self.num_layers):
            h = self._run_layer(h, layer_idx, loop_idx, cos_b, sin_b, None, hooks, use_npu=use_npu)
        h = _rms_norm_f32(h, self._final_norm_w, self.rms_eps)
        if hooks is not None:
            h = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h.to(torch.bfloat16)).float()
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
