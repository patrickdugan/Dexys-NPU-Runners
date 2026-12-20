"""AMD XDNA2 Deli-Sliced NPU Runner for Sapient HRM-Text-1B (Hierarchical Reasoning Model).

Runs sapientinc/HRM-Text-1B (~1B dual-timescale recurrent Transformer: 16-layer L_module +
16-layer H_module iterating H_cycles x (L_cycles + 1) = 2 x 4 -> 128 executed logical layers,
hidden_size=1536, intermediate_size=4096, 12 MHA heads, head_dim=128, gated sigmoid attention
gqkv_proj [6144, 1536], parameterless Pre-RMSNorm + per-stack final RMSNorm, RoPE theta=10000,
embedding_scale=39.191836, PrefixLM bidirectional prompt masking, vocab=65536) directly on the
AMD Ryzen AI XDNA2 NPU (aie2p, 32 cores) from system RAM with 0 MiB discrete GPU VRAM:

  - 100% 512-aligned linear projections across all 32 physical layers + lm_head (0 padding):
      * Fused gqkv_proj BO: [1536 -> 6144] (gate, q, k, v in 1 NPU launch/layer!)
      * o_proj:             [1536 -> 1536]
      * Native on-NPU SwiGLU (act_mode=3): [1536 -> 4096] (1 NPU launch/layer!)
      * down_proj:          [4096 -> 1536]
      * lm_head:            [1536 -> 65536]
  - Exact PrefixLM mask (`token_type_ids == 1` bidirectional prefix, causal completion) matching
    sapientinc/HRM-Text-1B pre-training.
  - Elastic dual-timescale test-time compute (`h_cycles` / `n_loops`, `l_cycles`) with exact
    `per_loop` KV cache (128 slots at 2x3) and zero-blindness `last_loop` KV cache (32 slots,
    `commit_kv=False` on non-final cycles).
  - Full DeliHookBus mechanistic interpretability hooks at every L-cycle, H-cycle, and final state.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psutil
import torch
import torch.nn.functional as F

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.weights import DeliWeightStore
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


HRM_CONDITION_TOKENS: Dict[str, str] = {
    "direct": "<|object_ref_start|>",
    "cot": "<|object_ref_end|>",
    "noisy": "<|quad_start|>",
    "synth": "<|quad_end|>",
}


def format_hrm_prompt(prompt: str, condition: str = "synth,cot") -> str:
    """Format a prompt with official HRM-Text-1B condition tags (e.g. 'direct', 'synth,cot')."""
    tags = [t.strip().lower() for t in condition.split(",") if t.strip()]
    cond_str = "".join(HRM_CONDITION_TOKENS[t] for t in tags if t in HRM_CONDITION_TOKENS)
    return f"<|im_start|>{cond_str}{prompt}<|im_end|>"


def _rms_norm_paramless(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_hrm_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard halved RoPE: q,k [B, H, S, Dh], cos,sin [1, 1, S, Dh]."""
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def build_prefix_lm_mask(token_type_ids: torch.Tensor) -> torch.Tensor:
    """Build exact 4D boolean PrefixLM mask [B, 1, S, S]: causal OR (both tokens in prefix block == 1)."""
    B, S = token_type_ids.shape
    causal = torch.tril(torch.ones((S, S), dtype=torch.bool)).unsqueeze(0)  # [1, S, S]
    is_pref = (token_type_ids == 1)  # [B, S]
    both_pref = is_pref.unsqueeze(2) & is_pref.unsqueeze(1)  # [B, S, S]
    return (causal | both_pref).unsqueeze(1)  # [B, 1, S, S]


@dataclass
class HrmTextGenStats:
    prompt_tokens: int
    generated_tokens: int
    h_cycles: int
    l_cycles: int
    executed_layers: int
    kv_mode: str
    prefill_s: float
    decode_s: float
    npu_dispatches: int = 0

    @property
    def prefill_tps(self) -> float:
        return self.prompt_tokens / max(self.prefill_s, 1e-6)

    @property
    def decode_tps(self) -> float:
        return self.generated_tokens / max(self.decode_s, 1e-6)


class HrmTextNPURunner:
    """AMD XDNA2 NPU Runner for sapientinc/HRM-Text-1B (16L H + 16L L dual-timescale recurrent LM)."""

    def __init__(
        self,
        model_dir: Path | str,
        backend: Optional[Xdna2DeliBackend] = None,
        use_npu: bool = True,
        fast_mode: bool = True,
        stream_layers: Optional[bool] = None,
        pmode: str = "turbo",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))

        self.hidden_size = int(self.cfg["hidden_size"])
        self.intermediate_size = int(self.cfg["intermediate_size"])
        self.vocab_size = int(self.cfg["vocab_size"])
        self.num_layers_per_stack = int(self.cfg.get("num_layers_per_stack", self.cfg["num_hidden_layers"]))
        self.num_heads = int(self.cfg["num_attention_heads"])
        self.num_kv_heads = int(self.cfg.get("num_key_value_heads", self.num_heads))
        self.head_dim = int(self.cfg.get("head_dim", self.hidden_size // self.num_heads))
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.default_h_cycles = int(self.cfg.get("H_cycles", 2))
        self.default_l_cycles = int(self.cfg.get("L_cycles", 3))
        self.rms_eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(self.cfg.get("rope_theta", 10000.0))
        self.max_pos = int(self.cfg.get("max_position_embeddings", 4096))
        self.embedding_scale = float(self.cfg.get("embedding_scale", self.hidden_size ** 0.5))
        self.prefix_lm = bool(self.cfg.get("prefix_lm", True))
        self.eos_token_id = int(self.cfg.get("eos_token_id", 11))

        self.use_npu = use_npu
        self.fast_mode = fast_mode
        if fast_mode and use_npu:
            configure_low_cpu_host(1)

        if use_npu:
            self.backend = backend or Xdna2DeliBackend(lm_head_xclbin=None, pmode=pmode)
            self._owns_backend = backend is None
        else:
            self.backend = None
            self._owns_backend = False

        wbin = self.model_dir / "weights_q4_1.bin"
        wbin_gb = (wbin.stat().st_size / (1024**3)) if wbin.exists() else 0.65
        if stream_layers is None:
            avail_gb = psutil.virtual_memory().available / (1024**3)
            stream_layers = avail_gb < max(2.5, wbin_gb * 2.0 + 1.0)
        self.stream_layers = bool(stream_layers)

        glu_pairs: List[Tuple[str, str]] = []
        if use_npu and not self.stream_layers:
            for mod in ("L_module", "H_module"):
                for i in range(self.num_layers_per_stack):
                    pfx = f"model.{mod}.layers.{i}.mlp"
                    glu_pairs.append((f"{pfx}.gate_proj.weight", f"{pfx}.up_proj.weight"))

        self.store = DeliWeightStore(
            self.model_dir,
            backend=self.backend if use_npu else None,
            preload_npu_bos=use_npu and not self.stream_layers,
            stream_layers=self.stream_layers,
            preload_glu_pairs=glu_pairs or None,
        )

        self._z_L_init = self.store.scalars["model.z_L_init"].float().contiguous()
        self._inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))

    def close(self) -> None:
        self.store.close()
        if self._owns_backend and self.backend is not None:
            self.backend.close()
            self.backend = None

    def _embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if hasattr(self.store, "embed"):
            return self.store.embed(input_ids).float()
        return self.store.embed_lookup(input_ids).float()

    def _get_cos_sin(self, pos_offset: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(pos_offset, pos_offset + seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, self._inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # [S, Dh]
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]

    def _linear(self, name: str, x: torch.Tensor, use_npu: bool) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = x2d.shape[0]
        if not use_npu:
            if hasattr(self.store, "linear"):
                return self.store.linear(x2d, name, act_mode=0, use_npu=False).float().reshape(*orig_shape[:-1], -1)
            w = self.store.dequant_q4_1_cpu(name)
            return F.linear(x2d.float(), w).reshape(*orig_shape[:-1], w.shape[0])

        if M <= 512:
            return self.store.linear(x2d, name, act_mode=0, use_npu=True).float().reshape(*orig_shape[:-1], -1)
        parts = [
            self.store.linear(x2d[s0 : min(s0 + 512, M)], name, act_mode=0, use_npu=True).float()
            for s0 in range(0, M, 512)
        ]
        return torch.cat(parts, dim=0).reshape(*orig_shape[:-1], -1)

    def _swiglu(self, gate_name: str, up_name: str, x: torch.Tensor, use_npu: bool) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = x2d.shape[0]
        if not use_npu:
            if hasattr(self.store, "linear_glu"):
                return self.store.linear_glu(x2d, gate_name, up_name, use_npu=False).float().reshape(*orig_shape[:-1], -1)
            wg = self.store.dequant_q4_1_cpu(gate_name)
            wu = self.store.dequant_q4_1_cpu(up_name)
            xf = x2d.float()
            return (F.silu(F.linear(xf, wg)) * F.linear(xf, wu)).reshape(*orig_shape[:-1], wg.shape[0])

        if self.store._use_rtm2:
            if M <= 512:
                return self.store.linear_glu(x2d, gate_name, up_name, use_npu=True).float().reshape(*orig_shape[:-1], -1)
            parts = [
                self.store.linear_glu(x2d[s0 : min(s0 + 512, M)], gate_name, up_name, use_npu=True).float()
                for s0 in range(0, M, 512)
            ]
            return torch.cat(parts, dim=0).reshape(*orig_shape[:-1], -1)

        g = self._linear(gate_name, x, use_npu=True)
        u = self._linear(up_name, x, use_npu=True)
        return F.silu(g) * u

    def _run_stack(
        self,
        x: torch.Tensor,
        mod_name: str,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        cycle_tag: Tuple[str, int, int],
        kv_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]],
        use_npu: bool,
        commit_kv: bool = True,
        hooks: Optional[DeliHookBus] = None,
    ) -> torch.Tensor:
        """Run one 16-layer HrmTextStack (L_module or H_module) followed by stack final_norm."""
        B, S, D = x.shape
        H, Hkv, Dh = self.num_heads, self.num_kv_heads, self.head_dim
        q_dim = H * Dh
        kv_dim = Hkv * Dh
        stage_lbl, h_idx, l_idx = cycle_tag
        loop_id = h_idx * 16 + l_idx

        for i in range(self.num_layers_per_stack):
            pfx = f"model.{mod_name}.layers.{i}"
            h_norm = _rms_norm_paramless(x, self.rms_eps)
            gqkv = self._linear(f"{pfx}.attn.gqkv_proj.weight", h_norm, use_npu=use_npu)
            gate, q, k, v = gqkv.split([q_dim, q_dim, kv_dim, kv_dim], dim=-1)

            q = q.view(B, S, H, Dh).transpose(1, 2)  # [B, H, S, Dh]
            k = k.view(B, S, Hkv, Dh).transpose(1, 2)
            v = v.view(B, S, Hkv, Dh).transpose(1, 2)
            gate = gate.view(B, S, H, Dh)

            q, k = apply_hrm_rotary(q, k, cos, sin)

            kv_key = (stage_lbl, h_idx, l_idx, i)
            if kv_cache is not None:
                if kv_key in kv_cache:
                    pk, pv = kv_cache[kv_key]
                    k = torch.cat([pk, k], dim=2)
                    v = torch.cat([pv, v], dim=2)
                if commit_kv:
                    kv_cache[kv_key] = (k, v)

            k_att, v_att = k, v
            if self.kv_groups > 1:
                k_att = k.repeat_interleave(self.kv_groups, dim=1)
                v_att = v.repeat_interleave(self.kv_groups, dim=1)

            Sq, Sk = q.shape[2], k_att.shape[2]
            if attn_mask is not None and Sq == Sk:
                attn_y = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask)
            elif Sq == Sk:
                attn_y = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(Sq > 1))
            elif Sq == 1:
                attn_y = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
            else:
                past = Sk - Sq
                m = torch.ones((Sq, Sk), dtype=torch.bool)
                m[:, past:] = torch.tril(torch.ones((Sq, Sq), dtype=torch.bool))
                attn_y = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=m)

            # Sigmoid attention output gate -> o_proj
            attn_gated = (torch.sigmoid(gate) * attn_y.transpose(1, 2)).contiguous().view(B, S, q_dim)
            x = x + self._linear(f"{pfx}.attn.o_proj.weight", attn_gated, use_npu=use_npu)

            mlp_in = _rms_norm_paramless(x, self.rms_eps)
            glu = self._swiglu(f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight", mlp_in, use_npu=use_npu)
            x = x + self._linear(f"{pfx}.mlp.down_proj.weight", glu, use_npu=use_npu)

            if hooks is not None:
                x = hooks.emit(SliceSite(stage_lbl, i, loop_id, "resid_post"), x.to(torch.bfloat16)).float()

        x = _rms_norm_paramless(x, self.rms_eps)
        if hooks is not None:
            x = hooks.emit(SliceSite(stage_lbl, self.num_layers_per_stack, loop_id, "stack_norm"), x.to(torch.bfloat16)).float()
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
        l_cycles: Optional[int] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
        kv_mode: str = "per_loop",
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> torch.Tensor:
        """Dual-timescale HRM forward: H_cycles x (L_cycles L_module + 1 H_module) -> lm_head."""
        run_npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if (self.fast_mode and hooks is None) else hooks
        H_cyc = self.default_h_cycles if n_loops is None else int(n_loops)
        L_cyc = self.default_l_cycles if l_cycles is None else int(l_cycles)

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        B, S = input_ids.shape
        cos, sin = self._get_cos_sin(pos_offset, S)

        # PrefixLM bidirectional mask on initial prefill when token_type_ids is provided (or default all-prefix on pos_offset==0)
        attn_mask: Optional[torch.Tensor] = None
        if self.prefix_lm and pos_offset == 0 and S > 1:
            if token_type_ids is not None:
                attn_mask = build_prefix_lm_mask(token_type_ids)
            else:
                attn_mask = torch.ones((B, 1, S, S), dtype=torch.bool)

        z_H = self._embed_ids(input_ids) * self.embedding_scale
        z_L = self._z_L_init.view(1, 1, self.hidden_size).expand(B, S, self.hidden_size).contiguous()

        for h in range(H_cyc):
            for l in range(L_cyc):
                if kv_mode == "per_loop":
                    l_tag, l_commit = ("L", h, l), True
                elif kv_mode == "last_loop":
                    l_tag, l_commit = ("L", 0, 0), (h == H_cyc - 1 and l == L_cyc - 1)
                else:
                    raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected 'per_loop' or 'last_loop'")
                z_L = self._run_stack(
                    z_L + z_H, "L_module", cos, sin, attn_mask, l_tag, kv_cache, run_npu, commit_kv=l_commit, hooks=active_hooks
                )

            if kv_mode == "per_loop":
                h_tag, h_commit = ("H", h, L_cyc), True
            else:
                h_tag, h_commit = ("H", 0, 0), (h == H_cyc - 1)
            z_H = self._run_stack(
                z_H + z_L, "H_module", cos, sin, attn_mask, h_tag, kv_cache, run_npu, commit_kv=h_commit, hooks=active_hooks
            )

        return self._linear("lm_head.weight", z_H, use_npu=run_npu)

    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        n_loops: int = 2,
        l_cycles: int = 3,
        eos_token_ids: Optional[set[int]] = None,
        kv_mode: str = "per_loop",
        prefix_lm_prompt: bool = True,
        return_stats: bool = False,
    ) -> Any:
        """Greedy autoregressive generation on AMD XDNA2 NPU with PrefixLM prefill & elastic (H, L) cycles."""
        eos = eos_token_ids if eos_token_ids is not None else {self.eos_token_id, 5}
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        prompt_len = int(input_ids.shape[1])
        kv: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
        tti = torch.ones_like(input_ids) if prefix_lm_prompt else torch.zeros_like(input_ids)

        st0 = self.backend.stats() if (self.use_npu and self.backend is not None) else None
        t0 = time.perf_counter()
        logits = self.forward(
            input_ids, n_loops=n_loops, l_cycles=l_cycles, token_type_ids=tti, kv_cache=kv, pos_offset=0, kv_mode=kv_mode
        )
        prefill_s = time.perf_counter() - t0

        next_tok = int(logits[0, -1].argmax().item())
        out_ids: List[int] = []
        pos = prompt_len

        t_dec0 = time.perf_counter()
        for step in range(max_new_tokens):
            if next_tok in eos:
                break
            out_ids.append(next_tok)
            if step + 1 >= max_new_tokens:
                break
            tok_t = torch.tensor([[next_tok]], dtype=torch.long)
            logits = self.forward(
                tok_t, n_loops=n_loops, l_cycles=l_cycles, kv_cache=kv, pos_offset=pos, kv_mode=kv_mode
            )
            next_tok = int(logits[0, -1].argmax().item())
            pos += 1
        decode_s = time.perf_counter() - t_dec0

        if return_stats:
            npu_ops = 0
            if st0 is not None and self.backend is not None:
                st1 = self.backend.stats()
                npu_ops = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])
            return out_ids, HrmTextGenStats(
                prompt_tokens=prompt_len,
                generated_tokens=len(out_ids),
                h_cycles=n_loops,
                l_cycles=l_cycles,
                executed_layers=n_loops * (l_cycles + 1) * self.num_layers_per_stack,
                kv_mode=kv_mode,
                prefill_s=prefill_s,
                decode_s=decode_s,
                npu_dispatches=npu_ops,
            )
        return out_ids
