"""AMD XDNA2 Deli-Sliced NPU Runner for Data Goblin Aleph-A-1B (weight-tied looped transformer).

Runs Data Goblin Aleph-A-1B (999.35M unique params: 14 physical blocks executed across 24 logical
depth steps via schedule(r=2, s=1) = [0] + [1..10]*r + [11, 12]*s + [13], width=2048, 16Q/4KV GQA,
head_dim=128, interleaved complex RoPE base=10000, pre-RMSNorm + final RMSNorm, tied 49,152x2048
embed/lm_head, shell ff=8192, shared core ff=8960) directly on the AMD Ryzen AI XDNA2 NPU
(aie2p, 32 cores) from system RAM with 0 MiB discrete GPU VRAM:

  - Fused QKV BOs ([3072, 2048], 100% 512-aligned, 1 NPU dispatch/block) across all 14 blocks.
  - Native on-NPU SwiGLU (act_mode=3, 1 NPU dispatch/block) across both shell (8192) and core (8960).
  - Tied lm_head ([49152, 2048], 100% 512-aligned) on XDNA2 + exact Q8_0 input embedding table.
  - Elastic test-time compute (`n_loops` / `core_passes` r >= 1, `answer_passes` s >= 1) with
    exact `per_loop` KV cache and zero-blindness `last_loop` KV cache (commit_kv=False on r < R-1).
  - Full DeliHookBus mechanistic interpretability hooks at every logical visit and final_norm.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
import torch
import torch.nn.functional as F

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.weights import DeliWeightStore
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


def aleph_schedule(core_passes: int = 2, answer_passes: int = 1) -> List[int]:
    """Exact match to DataGoblin training/aleph_rlt_placement/gym.py schedule(r, s)."""
    if core_passes < 1 or answer_passes < 1:
        raise ValueError("core_passes and answer_passes must be >= 1")
    return [0] + list(range(1, 11)) * core_passes + [11, 12] * answer_passes + [13]


def apply_aleph_rotary(x: torch.Tensor, positions: torch.Tensor, rope_base: float = 10000.0) -> torch.Tensor:
    """Exact match to DataGoblin colab10m.py interleaved complex rotary(x, positions).

    x: [B, H, S, Dh], positions: [B, S] or [S].
    """
    Dh = x.shape[-1]
    freq = rope_base ** (-torch.arange(0, Dh, 2, dtype=torch.float32) / Dh)
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    phase = positions.float()[:, :, None] * freq  # [B, S, Dh//2]
    c = phase.cos()[:, None, :, :]  # [B, 1, S, Dh//2]
    s = phase.sin()[:, None, :, :]
    xf = x.float()
    a, b = xf[..., ::2], xf[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)


@dataclass
class AlephGenStats:
    prompt_tokens: int
    generated_tokens: int
    core_passes: int
    answer_passes: int
    executed_blocks: int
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


class AlephNPURunner:
    """AMD XDNA2 NPU Runner for Data Goblin Aleph-A-1B (14 physical blocks -> 24+ logical steps)."""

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
        self.vocab_size = int(self.cfg["vocab_size"])
        self.num_heads = int(self.cfg["num_attention_heads"])
        self.num_kv_heads = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg.get("head_dim", self.hidden_size // self.num_heads))
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.num_physical_blocks = int(self.cfg.get("num_physical_blocks", 14))
        self.shell_ff = int(self.cfg.get("shell_and_answer_ff", 4 * self.hidden_size))
        self.core_ff = int(self.cfg.get("core_ff", 8960))
        self.default_core_passes = int(self.cfg.get("core_passes", 2))
        self.default_answer_passes = int(self.cfg.get("answer_passes", 1))
        self.rope_base = float(self.cfg.get("rope_base", 10000.0))
        self.max_pos = int(self.cfg.get("max_position_embeddings", 2048))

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
        wbin_gb = (wbin.stat().st_size / (1024**3)) if wbin.exists() else 0.7
        if stream_layers is None:
            avail_gb = psutil.virtual_memory().available / (1024**3)
            stream_layers = avail_gb < max(2.5, wbin_gb * 2.0 + 1.0)
        self.stream_layers = bool(stream_layers)

        qkv_groups: List[List[str]] = []
        glu_pairs: List[Tuple[str, str]] = []
        if use_npu and not self.stream_layers:
            for i in range(self.num_physical_blocks):
                qkv_groups.append([f"blocks.{i}.q.weight", f"blocks.{i}.kp.weight", f"blocks.{i}.v.weight"])
                glu_pairs.append((f"blocks.{i}.gate.weight", f"blocks.{i}.up.weight"))

        self.store = DeliWeightStore(
            self.model_dir,
            backend=self.backend if use_npu else None,
            preload_npu_bos=use_npu and not self.stream_layers,
            stream_layers=self.stream_layers,
            preload_fused_groups=qkv_groups or None,
            preload_glu_pairs=glu_pairs or None,
        )

        self._norms_f32: Dict[str, torch.Tensor] = {
            k: v.float().contiguous() for k, v in self.store.scalars.items()
        }

    def close(self) -> None:
        self.store.close()
        if self._owns_backend and self.backend is not None:
            self.backend.close()
            self.backend = None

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

    def _linear_qkv(self, block_idx: int, x: torch.Tensor, use_npu: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        names = [f"blocks.{block_idx}.q.weight", f"blocks.{block_idx}.kp.weight", f"blocks.{block_idx}.v.weight"]
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = x2d.shape[0]
        if not use_npu:
            if hasattr(self.store, "linear_multi"):
                q, k, v = self.store.linear_multi(x2d, names, use_npu=False)
                return (
                    q.float().reshape(*orig_shape[:-1], -1),
                    k.float().reshape(*orig_shape[:-1], -1),
                    v.float().reshape(*orig_shape[:-1], -1),
                )
            return (
                self._linear(names[0], x, use_npu=False),
                self._linear(names[1], x, use_npu=False),
                self._linear(names[2], x, use_npu=False),
            )
        if M <= 512:
            q, k, v = self.store.linear_multi(x2d, names, use_npu=True)
            return (
                q.float().reshape(*orig_shape[:-1], -1),
                k.float().reshape(*orig_shape[:-1], -1),
                v.float().reshape(*orig_shape[:-1], -1),
            )
        qs, ks, vs = [], [], []
        for s0 in range(0, M, 512):
            q, k, v = self.store.linear_multi(x2d[s0 : min(s0 + 512, M)], names, use_npu=True)
            qs.append(q.float())
            ks.append(k.float())
            vs.append(v.float())
        return (
            torch.cat(qs, dim=0).reshape(*orig_shape[:-1], -1),
            torch.cat(ks, dim=0).reshape(*orig_shape[:-1], -1),
            torch.cat(vs, dim=0).reshape(*orig_shape[:-1], -1),
        )

    def _swiglu(self, block_idx: int, x: torch.Tensor, use_npu: bool) -> torch.Tensor:
        g_name = f"blocks.{block_idx}.gate.weight"
        u_name = f"blocks.{block_idx}.up.weight"
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = x2d.shape[0]
        if not use_npu:
            if hasattr(self.store, "linear_glu"):
                return self.store.linear_glu(x2d, g_name, u_name, use_npu=False).float().reshape(*orig_shape[:-1], -1)
            wg = self.store.dequant_q4_1_cpu(g_name)
            wu = self.store.dequant_q4_1_cpu(u_name)
            xf = x2d.float()
            return (F.silu(F.linear(xf, wg)) * F.linear(xf, wu)).reshape(*orig_shape[:-1], wg.shape[0])

        if self.store._use_rtm2:
            if M <= 512:
                return self.store.linear_glu(x2d, g_name, u_name, use_npu=True).float().reshape(*orig_shape[:-1], -1)
            parts = [
                self.store.linear_glu(x2d[s0 : min(s0 + 512, M)], g_name, u_name, use_npu=True).float()
                for s0 in range(0, M, 512)
            ]
            return torch.cat(parts, dim=0).reshape(*orig_shape[:-1], -1)

        g = self._linear(g_name, x, use_npu=True)
        u = self._linear(u_name, x, use_npu=True)
        return F.silu(g) * u

    def _run_block(
        self,
        h: torch.Tensor,
        block_idx: int,
        positions: torch.Tensor,
        kv_key: Tuple[int, int],
        kv_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]],
        use_npu: bool,
        commit_kv: bool = True,
    ) -> torch.Tensor:
        """Execute one Aleph physical block: h + o(attn(n1(h))) -> h + down(silu(gate(n2(h))) * up(n2(h)))."""
        B, S, D = h.shape
        z1 = F.rms_norm(h.float(), (D,), self._norms_f32[f"blocks.{block_idx}.n1.weight"], eps=None)

        q, k, v = self._linear_qkv(block_idx, z1, use_npu=use_npu)
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_aleph_rotary(q, positions, self.rope_base)
        k = apply_aleph_rotary(k, positions, self.rope_base)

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
            a = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(Sq > 1))
        elif Sq == 1:
            a = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        else:
            past = Sk - Sq
            mask = torch.ones((Sq, Sk), dtype=torch.bool)
            mask[:, past:] = torch.tril(torch.ones((Sq, Sq), dtype=torch.bool))
            a = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask)

        h = h + self._linear(f"blocks.{block_idx}.o.weight", a.transpose(1, 2).contiguous().view(B, S, D), use_npu=use_npu)
        z2 = F.rms_norm(h.float(), (D,), self._norms_f32[f"blocks.{block_idx}.n2.weight"], eps=None)
        glu = self._swiglu(block_idx, z2, use_npu=use_npu)
        h = h + self._linear(f"blocks.{block_idx}.down.weight", glu, use_npu=use_npu)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
        answer_passes: Optional[int] = None,
        kv_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None,
        pos_offset: int = 0,
        kv_mode: str = "per_loop",
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> torch.Tensor:
        """Forward pass following schedule(r=n_loops, s=answer_passes) = [0] + [1..10]*r + [11,12]*s + [13]."""
        run_npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if (self.fast_mode and hooks is None) else hooks
        r_passes = self.default_core_passes if n_loops is None else int(n_loops)
        s_passes = self.default_answer_passes if answer_passes is None else int(answer_passes)

        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        B, S = input_ids.shape
        positions = torch.arange(pos_offset, pos_offset + S, dtype=torch.long).unsqueeze(0).expand(B, S)

        h = self._embed_ids(input_ids)
        sched = aleph_schedule(r_passes, s_passes)
        # Track visit count per physical block for exact per_loop vs last_loop KV keying
        total_visits: Dict[int, int] = {}
        for blk in sched:
            total_visits[blk] = total_visits.get(blk, 0) + 1
        seen_visits: Dict[int, int] = {}

        for step_idx, blk in enumerate(sched):
            v_idx = seen_visits.get(blk, 0)
            seen_visits[blk] = v_idx + 1
            if kv_mode == "per_loop":
                kv_key = (blk, v_idx)
                commit_kv = True
            elif kv_mode == "last_loop":
                kv_key = (blk, 0)
                commit_kv = (v_idx == total_visits[blk] - 1)
            else:
                raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected 'per_loop' or 'last_loop'")

            h = self._run_block(h, blk, positions, kv_key, kv_cache, run_npu, commit_kv=commit_kv)
            if active_hooks is not None:
                stage = "shell" if blk in (0, 13) else ("core" if 1 <= blk <= 10 else "answer")
                h = active_hooks.emit(SliceSite(stage, blk, v_idx, "resid_post"), h.to(torch.bfloat16)).float()

        h = F.rms_norm(h.float(), (self.hidden_size,), self._norms_f32["norm.weight"], eps=None)
        if active_hooks is not None:
            h = active_hooks.emit(SliceSite("final", len(sched), 0, "final_norm"), h.to(torch.bfloat16)).float()

        return self._linear("lm_head.weight", h, use_npu=run_npu)

    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        n_loops: int = 2,
        answer_passes: int = 1,
        eos_token_ids: Optional[set[int]] = None,
        kv_mode: str = "per_loop",
        return_stats: bool = False,
    ) -> Any:
        """Greedy autoregressive generation on AMD XDNA2 NPU with elastic (r, s) depth."""
        eos = eos_token_ids if eos_token_ids is not None else {0, 2}
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        prompt_len = int(input_ids.shape[1])
        kv: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}

        st0 = self.backend.stats() if (self.use_npu and self.backend is not None) else None
        t0 = time.perf_counter()
        logits = self.forward(
            input_ids, n_loops=n_loops, answer_passes=answer_passes, kv_cache=kv, pos_offset=0, kv_mode=kv_mode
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
                tok_t, n_loops=n_loops, answer_passes=answer_passes, kv_cache=kv, pos_offset=pos, kv_mode=kv_mode
            )
            next_tok = int(logits[0, -1].argmax().item())
            pos += 1
        decode_s = time.perf_counter() - t_dec0

        if return_stats:
            npu_ops = 0
            if st0 is not None and self.backend is not None:
                st1 = self.backend.stats()
                npu_ops = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])
            return out_ids, AlephGenStats(
                prompt_tokens=prompt_len,
                generated_tokens=len(out_ids),
                core_passes=n_loops,
                answer_passes=answer_passes,
                executed_blocks=len(aleph_schedule(n_loops, answer_passes)),
                kv_mode=kv_mode,
                prefill_s=prefill_s,
                decode_s=decode_s,
                npu_dispatches=npu_ops,
            )
        return out_ids
