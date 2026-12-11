"""ANE-Inspired Deli-Sliced AMD XDNA2 NPU Runner for Nanbeige 4.2-3B & 4.3-3B (Looped Transformer)."""
from __future__ import annotations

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
from npu_deli.gguf_store import NanbeigeGGUFWeightStore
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
    """Deli-sliced AMD XDNA2 NPU runner for Nanbeige 4.2-3B & 4.3-3B (22 physical layers x num_loops).

    Accepts either a converted Q4_1 NPU checkpoint directory (`manifest.json` + `weights_q4_1.bin`)
    or a direct local `.gguf` file (`Q4_K_M`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`).
    """

    def __init__(
        self,
        model_dir: Path,
        backend: Optional[Xdna2DeliBackend] = None,
        use_npu: bool = True,
        fast_mode: bool = False,
        disk_cache_dir: Optional[Path] = None,
        load_gguf_vocab: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.use_npu = use_npu and (backend is not None)
        self.fast_mode = fast_mode
        if self.fast_mode:
            configure_low_cpu_host(1)
        if self.model_dir.is_file() and self.model_dir.suffix.lower() == ".gguf":
            self.store = NanbeigeGGUFWeightStore(
                self.model_dir,
                backend=backend if self.use_npu else None,
                preload_npu_bos=self.use_npu,
                load_vocab=load_gguf_vocab,
                disk_cache_dir=disk_cache_dir,
            )
        else:
            self.store = DeliWeightStore(
                self.model_dir,
                backend=backend if self.use_npu else None,
                preload_npu_bos=self.use_npu,
            )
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

    def _get_rope_positions(self, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lookup RoPE (cos, sin) for arbitrary per-batch position_ids [B] or [B, S] -> contiguous FP32."""
        need = int(pos_ids.max().item()) + 1
        if need > self._rope_cos.shape[0]:
            new_len = max(need, self._rope_cos.shape[0] * 2)
            self._rope_cos, self._rope_sin = _build_rope(new_len, self.head_dim, self.rope_theta, offset=0)
        idx = pos_ids.clamp_min(0)
        return self._rope_cos[idx].contiguous(), self._rope_sin[idx].contiguous()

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
        start_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        B, S, H = h.shape
        in_norm_w, post_norm_w = self._layer_norms[layer_idx]

        h_f = h if h.dtype == torch.float32 else h.float()
        if active_hooks is not None:
            h_f = active_hooks.emit(SliceSite("recurrent", layer_idx, loop_idx, "resid_pre"), h_f.to(torch.bfloat16)).float()

        # Fast zero-PyTorch C++ AVX2 decode path for S == 1 with KV cache on mm_rtm2_glu!
        if (
            S == 1
            and kv_cache is not None
            and npu
            and self.store._use_rtm2
            and self.store.backend is not None
            and active_hooks is None
            and tuple(self._layer_qkv_names[layer_idx]) in self.store._fused_bos
        ):
            b_eng = self.store.backend
            h2d = h_f.reshape(B, H).contiguous()
            h_bf = torch.empty((B, H), dtype=torch.bfloat16)
            b_eng.rmsnorm_f32_to_bf16(h_bf, h2d, in_norm_w, self.rms_eps)
            qkv_cat, slices = self.store.linear_fused_raw(h_bf, self._layer_qkv_names[layer_idx])
            k_off = slices[0][1]
            v_off = k_off + slices[1][1]
            key_id = (layer_idx, loop_idx)
            prev_len = kv_cache[key_id][2] if key_id in kv_cache else 0
            kb, vb = ensure_kv_capacity(kv_cache, key_id, B, self.num_kv_heads, self.head_dim, prev_len + 1)
            kv_cache[key_id][2] = prev_len + 1
            wpos = torch.full((B,), prev_len, dtype=torch.int32)
            spos = start_pos.to(torch.int32).contiguous() if start_pos is not None else torch.zeros((B,), dtype=torch.int32)
            cos2d = cos_b.expand(B, 1, 1, self.head_dim).reshape(B, self.head_dim).contiguous()
            sin2d = sin_b.expand(B, 1, 1, self.head_dim).reshape(B, self.head_dim).contiguous()
            attn_bf = torch.empty((B, self.num_heads * self.head_dim), dtype=torch.bfloat16)
            b_eng.fused_gqa_decode(
                qkv_cat, k_off, v_off, self.num_heads, self.num_kv_heads, self.head_dim,
                cos2d, sin2d, kb, vb, wpos, spos, True, self.attn_scaling, attn_bf,
            )
            o_bf = self.store.linear(attn_bf, self._layer_o_names[layer_idx], act_mode=0, use_npu=True)
            b_eng.add_bf16_and_rmsnorm(h2d, o_bf, post_norm_w, h_bf, self.rms_eps)
            gn, un = self._layer_gu_names[layer_idx]
            mlp_in = self.store.linear_glu(h_bf, gn, un, use_npu=True)
            mlp_bf = self.store.linear(mlp_in, self._layer_down_names[layer_idx], act_mode=0, use_npu=True)
            b_eng.add_bf16_and_rmsnorm(h2d, mlp_bf, None, None, self.rms_eps)
            return h2d.view(B, 1, H)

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
            prev_len = kv_cache[key_id][2] if key_id in kv_cache else 0
            new_len = prev_len + S
            kb, vb = ensure_kv_capacity(kv_cache, key_id, B, self.num_kv_heads, self.head_dim, new_len)
            kb[:, :, prev_len:new_len, :] = k
            vb[:, :, prev_len:new_len, :] = v
            kv_cache[key_id][2] = new_len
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
            mask = (k_pos > q_pos).view(1, 1, 1, S_q, S_k)
            if start_pos is not None:
                pad_mask = (k_pos.view(1, 1, 1, 1, S_k) < start_pos.view(B, 1, 1, 1, 1))
                # Keep diagonal unmasked for padded query rows so softmax never divides 0/0 (NaN)
                diag = (k_pos == q_pos).view(1, 1, 1, S_q, S_k)
                mask = mask | (pad_mask & ~diag)
            scores = scores.masked_fill(mask, float("-inf"))
        elif start_pos is not None:
            k_pos = torch.arange(S_k).view(1, 1, 1, 1, S_k)
            scores = scores.masked_fill(k_pos < start_pos.view(B, 1, 1, 1, 1), float("-inf"))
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
        position_ids: Optional[torch.Tensor] = None,
        start_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        loops = self.default_loops if n_loops is None else n_loops
        if position_ids is not None:
            c, s = self._get_rope_positions(position_ids)
            cos_b, sin_b = c.unsqueeze(1), s.unsqueeze(1)  # [B, 1, S, D]
        else:
            cos_b, sin_b = self._get_rope(S, pos_offset)
        h = self.store.embed(input_ids).float()
        norm_w = self._final_norm_w

        for loop_idx in range(loops):
            if hooks is not None:
                h = hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h.to(torch.bfloat16)).float()
            for layer_idx in range(self.num_layers):
                h = self._run_layer(
                    h, layer_idx, loop_idx, cos_b, sin_b, kv_cache, hooks,
                    use_npu=use_npu, start_pos=start_pos,
                )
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
    def forward_decode_step_topk(
        self,
        token_ids: torch.Tensor,          # [B] or [B, 1]
        kv_cache: Dict[Tuple[int, int], list],
        write_pos: torch.Tensor,          # [B] int32 KV cache write index
        start_pos: torch.Tensor,          # [B] int32 first valid attended KV index
        rope_pos: torch.Tensor,           # [B] long RoPE position per stream
        n_loops: Optional[int] = None,
        top_k: int = 1,
        hooks: Optional[DeliHookBus] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Ultra-fast batched C++ AVX2 + XDNA2 mm_rtm2_glu decode step -> (vals [B, top_k], ids [B, top_k]).

        Zero PyTorch attention/norm ops and zero 170 MB FP32 logits allocation — hits 200-450+ tok/s at B=64..256!
        """
        ids_2d = token_ids.reshape(-1, 1)
        B = ids_2d.shape[0]
        H = self.hidden_size
        loops = self.default_loops if n_loops is None else n_loops
        b_eng = self.store.backend
        assert b_eng is not None and self.store._use_rtm2, "forward_decode_step_topk requires mm_rtm2_glu backend"

        cos2d, sin2d = self._get_rope_positions(rope_pos)  # [B, D] FP32
        wpos_i32 = write_pos.to(torch.int32).contiguous()
        spos_i32 = start_pos.to(torch.int32).contiguous()
        need_len = int(wpos_i32.max().item()) + 1

        h_f = self.store.embed(ids_2d).float().reshape(B, H).contiguous()
        h_bf = torch.empty((B, H), dtype=torch.bfloat16)
        attn_bf = torch.empty((B, self.num_heads * self.head_dim), dtype=torch.bfloat16)
        active_hooks = None if self.fast_mode else hooks

        for loop_idx in range(loops):
            if active_hooks is not None:
                h_f = active_hooks.emit(SliceSite("loop_entry", -1, loop_idx, "loop_boundary"), h_f.view(B, 1, H).to(torch.bfloat16)).float().reshape(B, H).contiguous()
            b_eng.rmsnorm_f32_to_bf16(h_bf, h_f, self._layer_norms[0][0], self.rms_eps)
            for li in range(self.num_layers):
                in_w, post_w = self._layer_norms[li]
                if active_hooks is not None:
                    h_f = active_hooks.emit(SliceSite("recurrent", li, loop_idx, "resid_pre"), h_f.view(B, 1, H).to(torch.bfloat16)).float().reshape(B, H).contiguous()
                    b_eng.rmsnorm_f32_to_bf16(h_bf, h_f, in_w, self.rms_eps)

                qkv_cat, slices = self.store.linear_fused_raw(h_bf, self._layer_qkv_names[li])
                k_off = slices[0][1]
                v_off = k_off + slices[1][1]
                key_id = (li, loop_idx)
                kb, vb = ensure_kv_capacity(kv_cache, key_id, B, self.num_kv_heads, self.head_dim, need_len)
                kv_cache[key_id][2] = max(kv_cache[key_id][2], need_len)

                b_eng.fused_gqa_decode(
                    qkv_cat, k_off, v_off, self.num_heads, self.num_kv_heads, self.head_dim,
                    cos2d, sin2d, kb, vb, wpos_i32, spos_i32, True, self.attn_scaling, attn_bf,
                )
                o_bf = self.store.linear(attn_bf, self._layer_o_names[li], act_mode=0, use_npu=True)
                if active_hooks is not None:
                    o_bf = active_hooks.emit(SliceSite("recurrent", li, loop_idx, "attn_out"), o_bf.view(B, 1, H)).reshape(B, H).contiguous()
                b_eng.add_bf16_and_rmsnorm(h_f, o_bf, post_w, h_bf, self.rms_eps)
                if active_hooks is not None:
                    h_f = active_hooks.emit(SliceSite("recurrent", li, loop_idx, "resid_mid"), h_f.view(B, 1, H).to(torch.bfloat16)).float().reshape(B, H).contiguous()
                    b_eng.rmsnorm_f32_to_bf16(h_bf, h_f, post_w, self.rms_eps)

                gn, un = self._layer_gu_names[li]
                mlp_in = self.store.linear_glu(h_bf, gn, un, use_npu=True)
                mlp_bf = self.store.linear(mlp_in, self._layer_down_names[li], act_mode=0, use_npu=True)
                if active_hooks is not None:
                    mlp_bf = active_hooks.emit(SliceSite("recurrent", li, loop_idx, "mlp_out"), mlp_bf.view(B, 1, H)).reshape(B, H).contiguous()

                fuse_next = (li + 1 < self.num_layers) and (active_hooks is None)
                next_w = self._layer_norms[li + 1][0] if fuse_next else None
                b_eng.add_bf16_and_rmsnorm(h_f, mlp_bf, next_w, h_bf if fuse_next else None, self.rms_eps)
                if active_hooks is not None:
                    h_f = active_hooks.emit(SliceSite("recurrent", li, loop_idx, "resid_post"), h_f.view(B, 1, H).to(torch.bfloat16)).float().reshape(B, H).contiguous()

            if not self.skip_loop_final_norm:
                if loop_idx + 1 < loops or active_hooks is not None:
                    h_f = _rms_norm_f32(h_f, self._final_norm_w, self.rms_eps).contiguous()
                else:
                    b_eng.rmsnorm_f32_to_bf16(h_bf, h_f, self._final_norm_w, self.rms_eps)
            if active_hooks is not None:
                h_f = active_hooks.emit(SliceSite("loop_exit", -1, loop_idx, "loop_boundary"), h_f.view(B, 1, H).to(torch.bfloat16)).float().reshape(B, H).contiguous()

        if self.skip_loop_final_norm or active_hooks is not None:
            if self.skip_loop_final_norm:
                h_f = _rms_norm_f32(h_f, self._final_norm_w, self.rms_eps).contiguous()
            if active_hooks is not None:
                h_f = active_hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), h_f.view(B, 1, H).to(torch.bfloat16)).float().reshape(B, H).contiguous()
            h_bf = h_f.to(torch.bfloat16).contiguous()

        return self.store.lm_head_topk(h_bf, top_k=top_k, logit_scale=1.0, use_npu=True)

    @torch.no_grad()
    def generate_batched(
        self,
        prompts_ids: List[List[int]],
        max_new_tokens: int = 32,
        n_loops: Optional[int] = None,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.95,
        pad_token_id: int = 0,
        eos_token_ids: Optional[set[int]] = None,
        hooks: Optional[DeliHookBus] = None,
        seed: Optional[int] = None,
        prefix_shared: bool = False,
    ) -> Tuple[List[List[int]], Dict[str, float]]:
        """High-throughput batched NPU generation (B=1..512) for distinct prompts or prefix-shared rollouts.

        When `prefix_shared=True`, `prompts_ids[0]` is prefilled ONCE (B=1) and its KV cache is broadcast
        across `B = len(prompts_ids)` parallel decode streams (zero redundant prefill!).
        """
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
                kv_cache=kv1, pos_offset=0, last_token_logits_only=True,
            )[:, -1, :]  # [1, V]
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
            # Prefill all prompts (supports variable lengths bit-identically via start_pos + pos_grid!)
            logits_pf = self.forward(
                input_ids, n_loops=loops, hooks=hooks, kv_cache=kv,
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
                n_loops=loops, top_k=eff_k, hooks=hooks,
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
