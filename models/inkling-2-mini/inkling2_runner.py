"""ANE-Inspired Deli-Sliced AMD XDNA2 NPU Runner for Inkling-2-Mini (inkling2_loop).

Implements the exact Inkling-2-Mini looped MoE architecture (24 physical layers, middle layers 6..17
looped 3x with cross-pass message mixing + low-rank gain/forget controllers, 128-expert top-8 MoE
with SiTU activation, Block Attention Residuals, causal ShortConv with dynamic global taps,
relative-position attention bias + attention sinks, and final logit softcapping).

All dense attention projections, MoE expert projections, and lm_head dispatch on AMD Ryzen AI XDNA2
(`dequant.xclbin + mm.xclbin`) from system RAM with 0 MiB discrete GPU VRAM, exposing `DeliHookBus`
hooks and a reusable 6-layer `InklingPreludeCheckpoint` for ANE-style mechinterp / BPD sweeps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host

from inkling_npu_store import InklingNpuWeightStore


def _rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        out = out * weight.float()
    return out


def _l2_clip(x: torch.Tensor, scale: Optional[torch.Tensor], threshold: float) -> torch.Tensor:
    """Exact match for llama_model_inkling2::graph::clip: x*scale, then clamp L2 norm to <= threshold."""
    xf = x.float()
    if scale is not None:
        xf = xf * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True).clamp(min=threshold)
    return xf * (threshold / norm)


@dataclass
class InklingCache:
    """Per-logical-layer KV and causal ShortConv history state across all 48 logical slots."""
    kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    conv: Dict[Tuple[int, str], torch.Tensor] = field(default_factory=dict)


@dataclass
class InklingPreludeCheckpoint:
    """Cached output of Inkling-2-Mini's 6-layer prelude (layers 0..5) for deli-sliced core replays."""
    cur: torch.Tensor
    blocks: List[torch.Tensor]
    seq_len: int


class Inkling2NPURunner:
    """Deli-sliced AMD XDNA2 NPU runner for Inkling-2-Mini (`inkling2_loop`)."""

    def __init__(
        self,
        gguf_path: Path,
        backend: Optional[Xdna2DeliBackend] = None,
        use_npu: bool = True,
        max_cached_experts: int = 512,
        cache_lm_head_npu: bool = False,
        load_vocab: bool = False,
        fast_mode: bool = False,
        disk_cache_dir: Optional[Path] = None,
    ) -> None:
        self.gguf_path = Path(gguf_path)
        self.use_npu = use_npu and (backend is not None)
        self.fast_mode = fast_mode
        if self.fast_mode:
            configure_low_cpu_host(1)
        self.store = InklingNpuWeightStore(
            gguf_path=self.gguf_path,
            backend=backend if self.use_npu else None,
            use_npu=self.use_npu,
            max_cached_experts=max_cached_experts,
            cache_lm_head_npu=cache_lm_head_npu,
            load_vocab=load_vocab,
            disk_cache_dir=disk_cache_dir,
        )
        kv = self.store.gguf.kv
        arch = kv.get("general.architecture", "inkling2_loop")
        if arch not in ("inkling2_loop", "inkling2"):
            raise ValueError(f"Expected inkling2_loop/inkling2 GGUF, got {arch!r}")

        p = arch
        self.n_phys = int(kv[f"{p}.block_count"])
        self.hidden_size = int(kv[f"{p}.embedding_length"])
        self.n_heads = int(kv[f"{p}.attention.head_count"][0])
        self.n_kv_heads = int(kv[f"{p}.attention.head_count_kv"][0])
        self.head_dim = int(kv[f"{p}.attention.key_length"])
        self.n_kv_groups = self.n_heads // self.n_kv_heads
        self.rms_eps = float(kv[f"{p}.attention.layer_norm_rms_epsilon"])

        self.n_experts = int(kv[f"{p}.expert_count"])
        self.n_experts_used = int(kv[f"{p}.expert_used_count"])
        self.expert_ff = int(kv[f"{p}.expert_feed_forward_length"])
        self.expert_weights_scale = float(kv.get(f"{p}.expert_weights_scale", 8.0))

        self.core_start = int(kv.get(f"{p}.loop.start", 6))
        self.core_end = int(kv.get(f"{p}.loop.end", 18))
        self.default_passes = int(kv.get(f"{p}.loop.count", 3))
        self.gate_rank = int(kv.get(f"{p}.loop.gate_rank", 64))

        self.vocab_padded = int(kv[f"{p}.vocab_size"])
        self.vocab_unpadded = int(kv[f"{p}.vocab_size_unpadded"])
        self.sliding_window = int(kv[f"{p}.attention.sliding_window"])
        self.is_swa_pattern = [bool(x) for x in kv[f"{p}.attention.sliding_window_pattern"]]
        self.l_cache = int(kv[f"{p}.shortconv.l_cache"])
        self.situ_beta = float(kv[f"{p}.activation.situ_beta"])
        self.situ_linear_beta = float(kv[f"{p}.activation.situ_linear_beta"])
        self.attn_res_block_size = int(kv[f"{p}.attn_res.block_size"])
        self.final_logit_softcapping = float(kv.get(f"{p}.final_logit_softcapping", 30.0))

        self.n_relative = int(kv[f"{p}.attention.relative_length"])
        self.n_relative_extent = int(kv[f"{p}.attention.relative_extent"])
        self.qk_clip = float(kv[f"{p}.attention.qk_clip"])
        self.relative_clip = float(kv[f"{p}.attention.relative_clip"])
        self.log_scale_floor = float(kv[f"{p}.attention.log_scale_floor"])
        self.log_scale_alpha = float(kv[f"{p}.attention.log_scale_alpha"])

        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        self.mix_scale = 1.0 / math.sqrt(self.hidden_size)

    def _mix(self, blocks: List[torch.Tensor], cur: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Block Attention Residuals: mix normalized [blocks[::-1], cur] with learned query [n_q, H]."""
        # Order in llama.cpp mix_stack: [norm(b_{n-1}), ..., norm(b_0), norm(cur)]
        seq = [_rms_norm(b, None, 1e-6) for b in reversed(blocks)] + [_rms_norm(cur, None, 1e-6)]
        states = torch.stack(seq, dim=1)  # [T, M, H]
        q = query.float()
        if q.ndim == 1:
            q = q.unsqueeze(0)  # [1, H]
        # scores[t, q_idx, m] = sum_h states[t, m, h] * q[q_idx, h] / sqrt(H)
        scores = torch.einsum("tmh,qh->tqm", states, q) * self.mix_scale
        weights = F.softmax(scores, dim=-1)  # [T, n_q, M]
        return torch.einsum("tqm,tmh->tqh", weights, states)  # [T, n_q, H]

    def _control(self, cur: torch.Tensor, msg: torch.Tensor, ip: int, ctrl_name: str) -> torch.Tensor:
        """Cross-pass gated residual mixing: (1 - tanh(forget)) * cur + tanh(gain) * msg."""
        w_down = self.store.get_small_fp32(f"blk.{ip}.loop_{ctrl_name}_ctrl_down.weight")      # [64, 4608]
        w_gain = self.store.get_small_fp32(f"blk.{ip}.loop_{ctrl_name}_ctrl_gain.weight")      # [2304, 64]
        w_forget = self.store.get_small_fp32(f"blk.{ip}.loop_{ctrl_name}_ctrl_forget.weight")  # [2304, 64]
        gate_in = torch.cat([_rms_norm(cur, None, 1e-6), _rms_norm(msg, None, 1e-6)], dim=-1)  # [T, 4608]
        h = F.linear(gate_in, w_down)
        gain = torch.tanh(F.linear(h, w_gain))
        forget = torch.tanh(F.linear(h, w_forget))
        return cur - forget * cur + gain * msg

    def _convolve(
        self,
        cur: torch.Tensor,  # [T, C]
        weight: torch.Tensor,  # [C, l_cache]
        dynamic: Optional[torch.Tensor],  # [T, n_heads * l_cache] or None
        cache: Optional[InklingCache],
        slot_key: Tuple[int, str],
    ) -> torch.Tensor:
        """Exact causal ShortConv + optional per-head dynamic taps + residual scale."""
        T, C = cur.shape
        lc = self.l_cache
        if cache is not None and slot_key in cache.conv:
            past = cache.conv[slot_key]  # [lc - 1, C]
        else:
            past = torch.zeros((lc - 1, C), dtype=torch.float32)

        x = torch.cat([past, cur.float()], dim=0)  # [T + lc - 1, C]
        if cache is not None:
            cache.conv[slot_key] = x[-(lc - 1) :].detach().clone()

        # Static depthwise causal conv: weight[:, 0] is oldest (t-(lc-1)), weight[:, lc-1] is current (t)
        # x_t = x.T -> [1, C, T + lc - 1], weight -> [C, 1, lc]
        out = F.conv1d(x.T.unsqueeze(0), weight.float().unsqueeze(1), groups=C).squeeze(0).T  # [T, C]

        if dynamic is not None:
            n_heads = dynamic.shape[-1] // lc
            d_head = C // n_heads
            dyn = dynamic.float().reshape(T, n_heads, lc)
            for lag in range(lc):
                # lag=0 corresponds to current window offset (lc - 1), lag=lc-1 to offset 0
                start = lc - 1 - lag
                win = x[start : start + T].reshape(T, n_heads, d_head)
                tap = dyn[:, :, lag : lag + 1]  # [T, n_heads, 1]
                out = out + (win * tap).reshape(T, C)

        denom = math.sqrt((2 if dynamic is not None else 1) * lc + 1)
        return (cur.float() + out) / denom

    def _run_moe(
        self,
        cur: torch.Tensor,  # [T, H]
        ip: int,
        use_npu: bool,
    ) -> torch.Tensor:
        """Exact Inkling-2-Mini 128-expert Top-8 MoE with Sigmoid+bias routing and SiTU activation."""
        T, H = cur.shape
        w_router = self.store.get_small_fp32(f"blk.{ip}.ffn_gate_inp.weight")  # [128, H]
        logits = F.linear(cur.float(), w_router)  # [T, 128]
        probs = torch.sigmoid(logits)
        b_name = f"blk.{ip}.exp_probs_b.bias"
        sel_scores = probs + self.store.get_small_fp32(b_name) if self.store.has_tensor(b_name) else probs

        topk_idx = torch.topk(sel_scores, k=self.n_experts_used, dim=-1).indices  # [T, 8]
        topk_w = torch.gather(probs, dim=-1, index=topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.expert_weights_scale

        gu_name = f"blk.{ip}.ffn_gate_up_exps.weight"
        dn_name = f"blk.{ip}.ffn_down_exps.weight"

        # Decode fast path (T == 1): all top-k active experts share the exact same input vector,
        # so dispatch all gate_up projections in a single fused C++ NPU call (1 input sync instead of 8!).
        out = torch.zeros((T, H), dtype=torch.float32)
        beta = self.situ_beta
        lb = self.situ_linear_beta

        if T == 1 and use_npu:
            exps = topk_idx[0].tolist()
            ws = topk_w[0].tolist()
            gus = self.store.linear_experts_multi(cur, gu_name, exps, use_npu=True)
            for e, w_s, gu in zip(exps, ws, gus):
                gate = gu[:, : self.expert_ff]
                up = gu[:, self.expert_ff :]
                act = (beta * torch.tanh(gate / beta)) * torch.sigmoid(gate)
                if lb > 0.0:
                    up = lb * torch.tanh(up / lb)
                mid = act * up
                dn = self.store.linear_expert(mid, dn_name, e, use_npu=True)
                out += dn * w_s
            return out

        # Group tokens by active expert so batched prefill saturates XDNA2 runtime-M tiles per expert!
        unique_experts = torch.unique(topk_idx).tolist()

        for e in unique_experts:
            tok_pos, slot_pos = torch.where(topk_idx == e)
            x_e = cur[tok_pos]  # [n_tok_e, H]
            gu = self.store.linear_expert(x_e, gu_name, e, use_npu=use_npu)  # [n_tok_e, 2 * n_ff]
            gate = gu[:, : self.expert_ff]
            up = gu[:, self.expert_ff :]
            act = (beta * torch.tanh(gate / beta)) * torch.sigmoid(gate)
            if lb > 0.0:
                up = lb * torch.tanh(up / lb)
            mid = act * up
            dn = self.store.linear_expert(mid, dn_name, e, use_npu=use_npu)  # [n_tok_e, H]
            w_e = topk_w[tok_pos, slot_pos].unsqueeze(-1)  # [n_tok_e, 1]
            out.index_add_(0, tok_pos, dn * w_e)

        return out

    def _run_layer(
        self,
        il: int,
        ip: int,
        stage: str,
        loop_idx: int,
        cur: torch.Tensor,  # [T, H]
        blocks: List[torch.Tensor],
        tau: torch.Tensor,  # [T, 1, 1]
        pos_offset: int,
        cache: Optional[InklingCache],
        hooks: Optional[DeliHookBus],
        messages: Optional[torch.Tensor] = None,  # [T, 4, H]
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        T, H = cur.shape
        is_swa = self.is_swa_pattern[ip]
        pfx = f"blk.{ip}"

        if active_hooks is not None:
            cur = active_hooks.emit(SliceSite(stage, ip, loop_idx, "resid_pre"), cur.unsqueeze(0)).squeeze(0)

        inp_sa = cur

        # 1. Block Attention Residuals for Q, K, V inputs
        rq_name = f"{pfx}.attn_res_query.weight"
        if self.store.has_tensor(rq_name):
            mixed = self._mix(blocks, cur, self.store.get_small_fp32(rq_name))
            if is_swa:
                in_q = in_k = in_v = mixed[:, 0, :]
            else:
                in_q, in_k, in_v = mixed[:, 0, :], mixed[:, 1, :], mixed[:, 2, :]
        else:
            in_q = in_k = in_v = cur

        # 2. Cross-pass loop controllers (passes 1..n_passes-1)
        if messages is not None:
            in_q = self._control(in_q, messages[:, 0, :], ip, "q")
            in_k = self._control(in_k, messages[:, 1, :], ip, "k")
            in_v = self._control(in_v, messages[:, 2, :], ip, "v")

        # 3. Input RMSNorms
        if is_swa:
            w_n = self.store.get_small_fp32(f"{pfx}.attn_norm.weight")
            if messages is not None:
                in_q = _rms_norm(in_q, w_n, self.rms_eps)
                in_k = _rms_norm(in_k, w_n, self.rms_eps)
                in_v = _rms_norm(in_v, w_n, self.rms_eps)
            else:
                in_q = _rms_norm(in_q, w_n, self.rms_eps)
                in_k = in_v = in_q
        else:
            in_q = _rms_norm(in_q, self.store.get_small_fp32(f"{pfx}.attn_q_inp_norm.weight"), self.rms_eps)
            in_k = _rms_norm(in_k, self.store.get_small_fp32(f"{pfx}.attn_k_inp_norm.weight"), self.rms_eps)
            in_v = _rms_norm(in_v, self.store.get_small_fp32(f"{pfx}.attn_v_inp_norm.weight"), self.rms_eps)

        # 4. Self-Attention projections (fused single-input sync on AMD XDNA2 NPU!)
        if in_q is in_k and in_q is in_v:
            q_raw, k_raw, v_raw, r_raw, gate_raw = self.store.linear_dense_multi(
                in_q,
                [
                    f"{pfx}.attn_q.weight",
                    f"{pfx}.attn_k.weight",
                    f"{pfx}.attn_v.weight",
                    f"{pfx}.attn_rel.weight",
                    f"{pfx}.attn_gate.weight",
                ],
                use_npu=npu,
            )
        else:
            q_raw, r_raw, gate_raw = self.store.linear_dense_multi(
                in_q,
                [f"{pfx}.attn_q.weight", f"{pfx}.attn_rel.weight", f"{pfx}.attn_gate.weight"],
                use_npu=npu,
            )
            k_raw = self.store.linear_dense(in_k, f"{pfx}.attn_k.weight", use_npu=npu)
            v_raw = self.store.linear_dense(in_v, f"{pfx}.attn_v.weight", use_npu=npu)

        k_dyn = None if is_swa else F.linear(in_k, self.store.get_small_fp32(f"{pfx}.attn_k_conv_proj.weight"))
        v_dyn = None if is_swa else F.linear(in_v, self.store.get_small_fp32(f"{pfx}.attn_v_conv_proj.weight"))
        k_conv = self._convolve(k_raw, self.store.get_small_fp32(f"{pfx}.attn_k_conv.weight"), k_dyn, cache, (il, "k"))
        v_conv = self._convolve(v_raw, self.store.get_small_fp32(f"{pfx}.attn_v_conv.weight"), v_dyn, cache, (il, "v"))

        q = _l2_clip(q_raw.reshape(T, self.n_heads, self.head_dim), self.store.get_small_fp32(f"{pfx}.attn_q_clip.weight"), self.qk_clip)
        k = _l2_clip(k_conv.reshape(T, self.n_kv_heads, self.head_dim), None, self.qk_clip)
        v = _rms_norm(v_conv.reshape(T, self.n_kv_heads, self.head_dim), None, self.rms_eps)
        r = _l2_clip(r_raw.reshape(T, self.n_heads, self.n_relative), self.store.get_small_fp32(f"{pfx}.attn_rel_clip.weight"), self.relative_clip)

        if not is_swa:
            q = q * tau
            r = r * tau

        # Update KV cache for logical slot il
        if cache is not None:
            if il in cache.kv:
                pk, pv = cache.kv[il]
                k_full = torch.cat([pk, k], dim=0)
                v_full = torch.cat([pv, v], dim=0)
            else:
                k_full, v_full = k, v
            if is_swa and k_full.shape[0] > self.sliding_window:
                cache.kv[il] = (k_full[-self.sliding_window :].detach(), v_full[-self.sliding_window :].detach())
            else:
                cache.kv[il] = (k_full.detach(), v_full.detach())
        else:
            k_full, v_full = k, v

        # Relative-position bias + per-query sink logit
        sinks = F.linear(in_q, self.store.get_small_fp32(f"{pfx}.attn_sink_proj.weight"))  # [T, n_heads]
        rel_bias_w = self.store.get_small_fp32(f"{pfx}.attn_rel_bias.weight")  # [n_extent, n_rel]
        n_extent = rel_bias_w.shape[0]
        rel_bias_pad = F.pad(rel_bias_w, (0, 0, 0, 1))  # [n_extent + 1, n_rel] (last row = 0)
        # bias_table: [T, n_heads, n_extent + 1]
        bias_table = torch.einsum("thr,er->the", r, rel_bias_pad) - sinks.unsqueeze(-1)

        # GQA Attention with relative bias & zero-sink softmax
        S_k = k_full.shape[0]
        k_rep = k_full.repeat_interleave(self.n_kv_groups, dim=1)  # [S_k, n_heads, head_dim]
        v_rep = v_full.repeat_interleave(self.n_kv_groups, dim=1)  # [S_k, n_heads, head_dim]

        # scores: [n_heads, T, S_k]
        scores = torch.einsum("qhd,khd->hqk", q, k_rep) * self.attn_scale

        q_pos = torch.arange(S_k - T, S_k).unsqueeze(1)  # [T, 1]
        k_pos = torch.arange(S_k).unsqueeze(0)           # [1, S_k]
        dist = (q_pos - k_pos).clamp(min=0, max=n_extent)  # [T, S_k]
        # Gather bias_table[t, h, dist[t, k]] -> [n_heads, T, S_k]
        bias_h = bias_table.permute(1, 0, 2)  # [n_heads, T, n_extent + 1]
        dist_exp = dist.unsqueeze(0).expand(self.n_heads, T, S_k)
        rel_b = torch.gather(bias_h, dim=2, index=dist_exp)
        scores = scores + rel_b

        mask = k_pos > q_pos
        if is_swa:
            mask = mask | ((q_pos - k_pos) >= self.sliding_window)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

        # Zero-sink softmax: append 0.0 column, softmax over S_k + 1, drop sink weight
        zero_col = torch.zeros((self.n_heads, T, 1), dtype=torch.float32)
        attn_w = F.softmax(torch.cat([scores, zero_col], dim=-1), dim=-1)[..., :-1]
        attn_out = torch.einsum("hqk,khd->qhd", attn_w, v_rep).reshape(T, self.n_heads * self.head_dim)

        # Output gate (precomputed in fused Q/Rel/Gate NPU call above) + wo (NPU) + attn_post_conv
        attn_out = attn_out * torch.sigmoid(gate_raw)
        wo_out = self.store.linear_dense(attn_out, f"{pfx}.attn_output.weight", use_npu=npu)
        cur = self._convolve(wo_out, self.store.get_small_fp32(f"{pfx}.attn_post_conv.weight"), None, cache, (il, "attn_post"))

        if active_hooks is not None:
            cur = active_hooks.emit(SliceSite(stage, ip, loop_idx, "attn_out"), cur.unsqueeze(0)).squeeze(0)

        # 5. Block Attention Residual stream boundary
        if ip % self.attn_res_block_size == 0:
            blocks.append(inp_sa)
        else:
            cur = inp_sa + cur

        ffn_inp = cur

        # 6. MoE FFN (with block residual mix + loop controller + RMSNorm + 128-expert Top-8 SiTU + post_conv)
        cur = self._mix(blocks, cur, self.store.get_small_fp32(f"{pfx}.ffn_res_query.weight"))[:, 0, :]
        if messages is not None:
            cur = self._control(cur, messages[:, 3, :], ip, "ffn")
        cur = _rms_norm(cur, self.store.get_small_fp32(f"{pfx}.ffn_norm.weight"), self.rms_eps)
        cur = self._run_moe(cur, ip, use_npu=npu)
        cur = self._convolve(cur, self.store.get_small_fp32(f"{pfx}.ffn_post_conv.weight"), None, cache, (il, "ffn_post"))

        if active_hooks is not None:
            cur = active_hooks.emit(SliceSite(stage, ip, loop_idx, "ffn_out"), cur.unsqueeze(0)).squeeze(0)

        cur = ffn_inp + cur
        if active_hooks is not None:
            cur = active_hooks.emit(SliceSite(stage, ip, loop_idx, "resid_post"), cur.unsqueeze(0)).squeeze(0)
        return cur

    def _compute_tau(self, seq_len: int, pos_offset: int) -> torch.Tensor:
        pos = torch.arange(pos_offset, pos_offset + seq_len, dtype=torch.float32) + 1.0
        scaled = (pos / self.log_scale_floor).clamp(min=1.0)
        tau = 1.0 + self.log_scale_alpha * torch.log(scaled)
        return tau.reshape(seq_len, 1, 1)

    @torch.no_grad()
    def run_prelude(
        self,
        input_ids: torch.Tensor,
        pos_offset: int = 0,
        cache: Optional[InklingCache] = None,
        hooks: Optional[DeliHookBus] = None,
        use_npu: Optional[bool] = None,
    ) -> InklingPreludeCheckpoint:
        """Run ONLY the 6-layer prelude (layers 0..5) and return a reusable deli-slice checkpoint."""
        assert input_ids.ndim == 2 and input_ids.shape[0] == 1
        S = input_ids.shape[1]
        tau = self._compute_tau(S, pos_offset)
        cur = self.store.embed(input_ids).squeeze(0)  # [S, H]
        cur = _rms_norm(cur, self.store.get_small_fp32("token_embd_norm.weight"), self.rms_eps)
        blocks: List[torch.Tensor] = []
        for il in range(self.core_start):
            cur = self._run_layer(il, il, "input", 0, cur, blocks, tau, pos_offset, cache, hooks, use_npu=use_npu)
        return InklingPreludeCheckpoint(cur=cur, blocks=blocks, seq_len=S)

    @torch.no_grad()
    def forward_from_prelude(
        self,
        ckpt: InklingPreludeCheckpoint,
        n_passes: Optional[int] = None,
        pos_offset: int = 0,
        cache: Optional[InklingCache] = None,
        hooks: Optional[DeliHookBus] = None,
        last_token_only: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        """Replay ONLY the looped core (6..17 x n_passes) + coda (18..23) + lm_head from a prelude checkpoint."""
        passes = self.default_passes if n_passes is None else n_passes
        tau = self._compute_tau(ckpt.seq_len, pos_offset)
        prelude = ckpt.cur
        prelude_blocks = list(ckpt.blocks)
        cur = prelude
        blocks = list(prelude_blocks)

        for p_idx in range(passes):
            bank: List[torch.Tensor] = []
            bank_out: Optional[torch.Tensor] = None
            if p_idx > 0:
                bank = blocks[len(prelude_blocks) + 1 :]
                bank_out = cur
                cur = prelude
                blocks = list(prelude_blocks)

            for ip in range(self.core_start, self.core_end):
                il = ip if p_idx == 0 else self.n_phys + (p_idx - 1) * (self.core_end - self.core_start) + (ip - self.core_start)
                if p_idx == 0:
                    cur = self._run_layer(il, ip, "recurrent", p_idx, cur, blocks, tau, pos_offset, cache, hooks, use_npu=use_npu)
                else:
                    assert bank_out is not None
                    msg_q = self.store.get_small_fp32(f"blk.{ip}.loop_msg_query.weight")  # [4, H]
                    msgs = self._mix(bank, bank_out, msg_q)  # [T, 4, H]
                    cur = self._run_layer(il, ip, "recurrent", p_idx, cur, blocks, tau, pos_offset, cache, hooks, messages=msgs, use_npu=use_npu)

        for il in range(self.core_end, self.n_phys):
            cur = self._run_layer(il, il, "output", passes, cur, blocks, tau, pos_offset, cache, hooks, use_npu=use_npu)

        # Output block
        cur = self._mix(blocks, cur, self.store.get_small_fp32("output_res_query.weight"))[:, 0, :]
        cur = _rms_norm(cur, self.store.get_small_fp32("output_norm.weight"), self.rms_eps)
        if last_token_only:
            cur = cur[-1:, :]

        logits = self.store.lm_head(cur, vocab_unpadded=self.vocab_unpadded, use_npu=use_npu)
        if self.final_logit_softcapping > 0.0:
            cap = self.final_logit_softcapping
            logits = cap * torch.tanh(logits / cap)
        return logits.unsqueeze(0)  # [1, T_out, vocab_unpadded]

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        n_passes: Optional[int] = None,
        pos_offset: int = 0,
        cache: Optional[InklingCache] = None,
        hooks: Optional[DeliHookBus] = None,
        last_token_only: bool = True,
        use_npu: Optional[bool] = None,
    ) -> torch.Tensor:
        ckpt = self.run_prelude(input_ids, pos_offset=pos_offset, cache=cache, hooks=hooks, use_npu=use_npu)
        return self.forward_from_prelude(
            ckpt,
            n_passes=n_passes,
            pos_offset=pos_offset,
            cache=cache,
            hooks=hooks,
            last_token_only=last_token_only,
            use_npu=use_npu,
        )

    def close(self) -> None:
        self.store.close()
