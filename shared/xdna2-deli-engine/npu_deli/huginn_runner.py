"""AMD XDNA2 Deli-Sliced NPU Runner for Huginn-0125 (tomg-group-umd/huginn-0125).

Runs Huginn-0125 (3.5B depth-recurrent looped transformer: 2 prelude + 4xR recurrent core
+ 2 coda SandwichBlocks, n_embd=5280, 55 MHA heads, head_dim=96, intermediate_size=17920,
adapter state-injection [x, e] -> D, qk_bias, interleaved complex RoPE base=50000,
vocab=65536) directly on the AMD Ryzen AI XDNA2 NPU (aie2p, 32 cores) with 0 MiB GPU VRAM:

  - Transparent K/N zero-padding in DeliWeightStore (5280 -> 5632/5376, 10560 -> 10752,
    15840 -> 15872) gives mathematically exact matmuls on mm_rtm2_glu.xclbin.
  - Native on-NPU fused QKV (1 BO/layer) + native on-NPU SwiGLU (act_mode=3, 17920=35x512
    exact N alignment, 1 BO/layer) across all 8 physical SandwichBlocks + adapter + lm_head.
  - Elastic test-time recurrence `n_loops` (1..64+, default 32) with both exact `per_loop`
    KV caching (matching HuginnDynamicCache 'full') and compact `last_loop` KV caching.
  - Full DeliHookBus mechanistic interpretability hooks at prelude, core (per-loop), coda,
    and final_norm boundaries.
"""
from __future__ import annotations

import json
import math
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


def precompute_huginn_freqs_cis(head_dim: int, max_seq_len: int, rope_base: float = 50000.0) -> torch.Tensor:
    """Exact match to tomg-group-umd/huginn-0125 precompute_freqs_cis -> [1, S, 1, head_dim//2, 2]."""
    inv_freqs = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freqs).float()
    return torch.stack([torch.cos(freqs)[None, :, None, :], torch.sin(freqs)[None, :, None, :]], dim=4)


def apply_huginn_rotary(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to apply_rotary_emb_complex_like: q,k [B, S, H, Dh], freqs_cis [1, S, 1, Dh//2, 2]."""
    qk = torch.cat([q, k], dim=2).unflatten(dim=-1, sizes=(-1, 2)).float()
    rot = torch.stack(
        [
            qk[..., 0] * freqs_cis[..., 0] - qk[..., 1] * freqs_cis[..., 1],
            qk[..., 1] * freqs_cis[..., 0] + qk[..., 0] * freqs_cis[..., 1],
        ],
        dim=-1,
    ).flatten(3)
    q_rot, k_rot = torch.split(rot, q.shape[2], dim=2)
    return q_rot, k_rot


def _rms_norm(x: torch.Tensor, weight_f32: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * weight_f32


def format_huginn_chat(user_prompt: str, system_prompt: str = "You are Huginn, a helpful AI assistant.") -> str:
    """Official Huginn-0125 chat prompt format."""
    return (
        f"<|begin_text|><|begin_header|>system<|end_header|>\n\n{system_prompt}<|end_turn|>"
        f"<|begin_header|>user<|end_header|>\n\n{user_prompt}<|end_turn|>"
        f"<|begin_header|>Huginn<|end_header|>\n\n"
    )


@dataclass
class HuginnGenStats:
    prompt_tokens: int
    generated_tokens: int
    n_loops: int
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


class HuginnNPURunner:
    """AMD XDNA2 NPU Runner for tomg-group-umd/huginn-0125 (2 + 4xR + 2 SandwichBlock looped LM)."""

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

        self.hidden_size = int(self.cfg["n_embd"])
        self.num_heads = int(self.cfg["n_heads"])
        self.num_kv_heads = int(self.cfg.get("num_key_value_heads", self.num_heads))
        self.head_dim = int(self.cfg.get("head_dim", self.hidden_size // self.num_heads))
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.intermediate_size = int(self.cfg["intermediate_size"])
        self.n_prelude = int(self.cfg.get("n_layers_in_prelude", 2))
        self.n_core = int(self.cfg.get("n_layers_in_recurrent_block", 4))
        self.n_coda = int(self.cfg.get("n_layers_in_coda", 2))
        self.mean_recurrence = int(self.cfg.get("mean_recurrence", 32))
        self.vocab_size = int(self.cfg.get("padded_vocab_size", self.cfg.get("vocab_size", 65536)))
        self.norm_eps = float(self.cfg.get("norm_eps", 1e-6))
        self.rope_base = float(self.cfg.get("rope_base", 50000.0))
        self.qk_bias_enabled = bool(self.cfg.get("qk_bias", True))
        self.block_size = int(self.cfg.get("block_size", 4096))

        init_vals = self.cfg.get("init_values") or {}
        self.embed_scale = float(init_vals.get("embed_scale", math.sqrt(self.hidden_size)))
        self.init_std = float(init_vals.get("std", math.sqrt(2.0 / (5.0 * self.hidden_size))))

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
        wbin_gb = (wbin.stat().st_size / (1024**3)) if wbin.exists() else 2.5
        if stream_layers is None:
            avail_gb = psutil.virtual_memory().available / (1024**3)
            stream_layers = avail_gb < max(4.5, wbin_gb * 2.0 + 1.5)
        self.stream_layers = bool(stream_layers)

        glu_pairs: List[Tuple[str, str]] = []
        if use_npu and not self.stream_layers:
            for stage, count in (("prelude", self.n_prelude), ("core_block", self.n_core), ("coda", self.n_coda)):
                for i in range(count):
                    pfx = f"transformer.{stage}.{i}.mlp"
                    glu_pairs.append((f"{pfx}.gate_proj.weight", f"{pfx}.up_proj.weight"))

        self.store = DeliWeightStore(
            self.model_dir,
            backend=self.backend if use_npu else None,
            preload_npu_bos=use_npu and not self.stream_layers,
            stream_layers=self.stream_layers,
            preload_glu_pairs=glu_pairs or None,
        )

        self._scalars_f32: Dict[str, torch.Tensor] = {
            k: v.float().contiguous() for k, v in self.store.scalars.items()
        }
        self._freqs_cis = precompute_huginn_freqs_cis(self.head_dim, self.block_size, self.rope_base)

    def close(self) -> None:
        self.store.close()
        if self._owns_backend and self.backend is not None:
            self.backend.close()
            self.backend = None

    def _get_freqs(self, pos_offset: int, seq_len: int) -> torch.Tensor:
        need = pos_offset + seq_len
        if need > self._freqs_cis.shape[1]:
            new_len = max(need, self._freqs_cis.shape[1] * 2)
            self._freqs_cis = precompute_huginn_freqs_cis(self.head_dim, new_len, self.rope_base)
        return self._freqs_cis[:, pos_offset:need]

    def _embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if hasattr(self.store, "embed"):
            return self.store.embed(input_ids).float()
        return self.store.embed_lookup(input_ids).float()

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

    def _run_sandwich_block(
        self,
        x: torch.Tensor,
        prefix: str,
        freqs_cis: torch.Tensor,
        kv_key: Tuple[str, int, int],
        kv_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]],
        use_npu: bool,
        commit_kv: bool = True,
    ) -> torch.Tensor:
        """Execute one Huginn SandwichBlock: norm_2(attn(norm_1(x)) + x) -> norm_4(mlp(norm_3(x)) + x)."""
        B, S, E = x.shape

        # 1. Pre-norm + Fused Wqkv + qk_bias + complex RoPE + causal SDPA + attn.proj + post-norm_2
        h1 = _rms_norm(x, self._scalars_f32[f"{prefix}.norm_1.weight"], self.norm_eps)
        qkv = self._linear(f"{prefix}.attn.Wqkv.weight", h1, use_npu=use_npu)
        kv_dim = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([self.hidden_size, kv_dim, kv_dim], dim=-1)
        q = q.view(B, S, self.num_heads, self.head_dim)
        k = k.view(B, S, self.num_kv_heads, self.head_dim)
        v = v.view(B, S, self.num_kv_heads, self.head_dim)

        if self.qk_bias_enabled and f"{prefix}.attn.qk_bias" in self._scalars_f32:
            qkb = self._scalars_f32[f"{prefix}.attn.qk_bias"]  # [2, 1, H, Dh]
            q = q + qkb[0]
            k = k + qkb[1]

        q, k = apply_huginn_rotary(q, k, freqs_cis)
        q = q.transpose(1, 2)  # [B, H, S, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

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
        if Sq == Sk:
            attn_y = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(Sq > 1))
        elif Sq == 1:
            attn_y = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        else:
            # Lower-right causal mask when chunked prefill extends existing KV cache
            past = Sk - Sq
            mask = torch.ones((Sq, Sk), dtype=torch.bool)
            mask[:, past:] = torch.tril(torch.ones((Sq, Sq), dtype=torch.bool))
            attn_y = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask)

        attn_flat = attn_y.transpose(1, 2).contiguous().view(B, S, E)
        attn_out = self._linear(f"{prefix}.attn.proj.weight", attn_flat, use_npu=use_npu)
        x = _rms_norm(attn_out + x, self._scalars_f32[f"{prefix}.norm_2.weight"], self.norm_eps)

        # 2. Pre-norm_3 + native on-NPU SwiGLU + mlp.proj + post-norm_4
        h3 = _rms_norm(x, self._scalars_f32[f"{prefix}.norm_3.weight"], self.norm_eps)
        glu = self._swiglu(f"{prefix}.mlp.gate_proj.weight", f"{prefix}.mlp.up_proj.weight", h3, use_npu=use_npu)
        mlp_out = self._linear(f"{prefix}.mlp.proj.weight", glu, use_npu=use_npu)
        x = _rms_norm(mlp_out + x, self._scalars_f32[f"{prefix}.norm_4.weight"], self.norm_eps)
        return x

    def initialize_state(
        self,
        input_embeds: torch.Tensor,
        init_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Exact match to RavenForCausalLM.initialize_state (trunc_normal_ * embed_scale, or zeros if scale=0)."""
        if init_scale <= 0.0:
            return torch.zeros_like(input_embeds)
        x = torch.empty_like(input_embeds)
        std = self.init_std * float(init_scale)
        torch.nn.init.trunc_normal_(x, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std, generator=generator)
        if self.embed_scale != 1.0:
            x = x * self.embed_scale
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
        kv_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
        kv_mode: str = "per_loop",
        anchor_loops: int = 8,
        init_scale: float = 1.0,
        input_states: Optional[torch.Tensor] = None,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
        generator: Optional[torch.Generator] = None,
        return_latents: bool = False,
    ) -> Any:
        """Forward pass: Prelude (2) -> Core (4 x n_loops) -> ln_f -> Coda (2) -> ln_f -> lm_head.

        kv_mode options:
          - "per_loop": exact per-loop KV slot ("core", r, i) for every r (HuginnDynamicCache 'full').
          - "last_loop": reads shared ("core", 0, i) on every loop r, commits only on r == loops - 1.
          - "compress_anchor" / "compress_anchor_4" / "compress_anchor_8" / "compress_anchor4" /
            "compress_anchor8" / "compress_anchor:<K>" / "compress_anchor_<K>": exact per-loop for
            r < anchor_loops (default 8, or K for explicit suffix), shared read+commit on
            ("core", anchor_loops, i) thereafter.
        """
        run_npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if (self.fast_mode and hooks is None) else hooks
        loops = self.mean_recurrence if n_loops is None else int(n_loops)

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        B, S = input_ids.shape
        freqs_cis = self._get_freqs(pos_offset, S)

        # 1. Token embeddings * embed_scale + Prelude (2 SandwichBlocks)
        e = self._embed_ids(input_ids)
        if self.embed_scale != 1.0:
            e = e * self.embed_scale

        for i in range(self.n_prelude):
            e = self._run_sandwich_block(
                e, f"transformer.prelude.{i}", freqs_cis, ("prelude", 0, i), kv_cache, run_npu, commit_kv=True
            )
            if active_hooks is not None:
                e = active_hooks.emit(SliceSite("prelude", i, 0, "resid_post"), e.to(torch.bfloat16)).float()

        # 2. Recurrent Core (4 SandwichBlocks x loops) with adapter([x, e]) state injection
        is_compress_anchor = False
        anc_k = int(anchor_loops)
        if kv_mode == "compress_anchor":
            is_compress_anchor = True
        elif kv_mode.startswith("compress_anchor:"):
            is_compress_anchor = True
            anc_k = int(kv_mode.split(":", 1)[1])
        elif kv_mode.startswith("compress_anchor_") and kv_mode[len("compress_anchor_"):].isdigit():
            is_compress_anchor = True
            anc_k = int(kv_mode[len("compress_anchor_"):])
        elif kv_mode.startswith("compress_anchor") and kv_mode[len("compress_anchor"):].isdigit():
            is_compress_anchor = True
            anc_k = int(kv_mode[len("compress_anchor"):])

        x = self.initialize_state(e, init_scale=init_scale, generator=generator) if input_states is None else input_states.clone().float()
        for r in range(loops):
            x = self._linear("transformer.adapter.weight", torch.cat([x, e], dim=-1), use_npu=run_npu)
            if kv_mode == "per_loop":
                kv_r, commit_kv = r, True
            elif kv_mode == "last_loop":
                kv_r, commit_kv = 0, (r == loops - 1)
            elif is_compress_anchor:
                if r < anc_k:
                    kv_r, commit_kv = r, True
                else:
                    kv_r, commit_kv = anc_k, (r == loops - 1)
            else:
                raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected per_loop, last_loop, or compress_anchor[_<K>]")
            for i in range(self.n_core):
                x = self._run_sandwich_block(
                    x, f"transformer.core_block.{i}", freqs_cis, ("core", kv_r, i), kv_cache, run_npu, commit_kv=commit_kv
                )
                if active_hooks is not None:
                    x = active_hooks.emit(SliceSite("core", i, r, "resid_post"), x.to(torch.bfloat16)).float()

        # First ln_f (end of iterate_forward)
        ln_f_w = self._scalars_f32["transformer.ln_f.weight"]
        x = _rms_norm(x, ln_f_w, self.norm_eps)
        latents = x

        # 3. Coda (2 SandwichBlocks) + Second ln_f + lm_head
        for i in range(self.n_coda):
            x = self._run_sandwich_block(
                x, f"transformer.coda.{i}", freqs_cis, ("coda", 0, i), kv_cache, run_npu
            )
            if active_hooks is not None:
                x = active_hooks.emit(SliceSite("coda", i, 0, "resid_post"), x.to(torch.bfloat16)).float()

        x = _rms_norm(x, ln_f_w, self.norm_eps)
        if active_hooks is not None:
            x = active_hooks.emit(SliceSite("final", self.n_coda, 0, "final_norm"), x.to(torch.bfloat16)).float()

        logits = self._linear("lm_head.weight", x, use_npu=run_npu)
        if return_latents:
            return logits, latents
        return logits

    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        n_loops: int = 32,
        eos_token_ids: Optional[set[int]] = None,
        kv_mode: str = "per_loop",
        anchor_loops: int = 8,
        init_scale: float = 1.0,
        seed: int = 42,
        return_stats: bool = False,
    ) -> Any:
        """Greedy autoregressive generation on AMD XDNA2 NPU with elastic test-time recurrence `n_loops`."""
        eos = eos_token_ids if eos_token_ids is not None else {65505, 65508}
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        prompt_len = int(input_ids.shape[1])
        gen = torch.Generator().manual_seed(seed)
        kv: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}

        st0 = self.backend.stats() if (self.use_npu and self.backend is not None) else None
        t0 = time.perf_counter()
        logits = self.forward(
            input_ids,
            n_loops=n_loops,
            kv_cache=kv,
            pos_offset=0,
            kv_mode=kv_mode,
            anchor_loops=anchor_loops,
            init_scale=init_scale,
            generator=gen,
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
                tok_t,
                n_loops=n_loops,
                kv_cache=kv,
                pos_offset=pos,
                kv_mode=kv_mode,
                anchor_loops=anchor_loops,
                init_scale=init_scale,
                generator=gen,
            )
            next_tok = int(logits[0, -1].argmax().item())
            pos += 1
        decode_s = time.perf_counter() - t_dec0

        if return_stats:
            npu_ops = 0
            if st0 is not None and self.backend is not None:
                st1 = self.backend.stats()
                npu_ops = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])
            return out_ids, HuginnGenStats(
                prompt_tokens=prompt_len,
                generated_tokens=len(out_ids),
                n_loops=n_loops,
                kv_mode=kv_mode,
                prefill_s=prefill_s,
                decode_s=decode_s,
                npu_dispatches=npu_ops,
            )
        return out_ids
