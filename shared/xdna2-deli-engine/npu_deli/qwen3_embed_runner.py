"""AMD XDNA2 Deli-Sliced NPU Runner for Qwen3-Embedding-8B (0.6B / 4B / 8B).

Runs Qwen/Qwen3-Embedding-8B (36-layer Qwen3 GQA 32Q/8KV, head_dim=128, per-head QK-Norm,
rope_theta=1e6, last-token pooling, Matryoshka dims 32..4096, L2 normalize) directly on the
AMD Ryzen AI XDNA2 NPU (aie2p, 32 cores) with 0 MiB discrete GPU VRAM:
  - 100% 512-aligned linear matrices (0 padding on mm_rtm2_glu.xclbin):
      * Fused QKV BO: [4096 -> 6144] (1 NPU launch per layer)
      * O proj:       [4096 -> 4096]
      * Native on-NPU SwiGLU (act_mode=3): [4096 -> 12288] (1 NPU launch per layer)
      * Down proj:    [12288 -> 4096]
  - Packed varlen batching (M <= 512): concatenates multiple texts end-to-end with zero pad
    waste and exact per-sequence causal attention + RoPE, saturating XDNA2's peak matrix tiles.
  - Chunked causal KV-cache path for long documents (>512 up to 32,768 tokens).
  - Supports BOTH converted Q4_1/Q8_0 checkpoints AND direct zero-copy `.gguf` files.
  - Supports resident zero-double-allocation fused BOs (~4.0 GB RAM) AND ultra-low-RAM
    `stream_layers=True` mode (~150 MB RAM total) for constrained hosts.
  - Built-in Theta LAPE & description embedding helpers (`embed_theta_lape`, `embed_theta_description`)
    so Theta weight-space pipelines run 100% locally on AMD XDNA2 with 0 MiB GPU VRAM.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import psutil
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.gguf_store import Qwen3EmbeddingGGUFWeightStore
from npu_deli.weights import DeliWeightStore
from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host


# Exact Theta LAPE prompt matching weightspacelabs/theta (theta/lape.py)
THETA_LAYER_PROMPT = (
    "Instruct: Represent the functional role of this PyTorch parameter tensor "
    "in its neural network (e.g. convolution weight, normalization bias, "
    "running statistic, attention projection, classifier) and its position in "
    "the architecture. Framework-specific wrapper names, naming-style "
    "differences and numeric indices are unimportant.\nQuery:"
)

DEFAULT_RETRIEVAL_INSTRUCT = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


def format_qwen3_instruct(task_description: str, query: str) -> str:
    return f"Instruct: {task_description}\nQuery:{query}"


def theta_layer_string(key: str, shape: Tuple[int, ...]) -> str:
    return f"name: {key}, shape: {shape}"


def _rms_norm(x: torch.Tensor, weight_f32: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * weight_f32


def _apply_rotary_halved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply halved-convention RoPE to x [H, S, D] or [B, H, S, D] with cos/sin broadcastable."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


@dataclass
class Qwen3EmbedStats:
    num_texts: int
    total_tokens: int
    packed_chunks: int
    dim: int
    elapsed_s: float
    npu_dispatches: int = 0

    @property
    def tok_per_sec(self) -> float:
        return self.total_tokens / max(self.elapsed_s, 1e-6)

    @property
    def texts_per_sec(self) -> float:
        return self.num_texts / max(self.elapsed_s, 1e-6)


class Qwen3EmbeddingTokenizer:
    """Fast self-contained Qwen3-Embedding tokenizer guaranteeing <|endoftext|> EOS termination."""

    def __init__(self, path: Path | str, eos_token_id: int = 151643) -> None:
        p = Path(path)
        self.eos_token_id = int(eos_token_id)
        self._hf_tok = None
        tok_json = (p / "tokenizer.json") if p.is_dir() else p
        if tok_json.is_file() and tok_json.name == "tokenizer.json":
            self._tok: Optional[Tokenizer] = Tokenizer.from_file(str(tok_json))
            eos_cand = self._tok.token_to_id("<|endoftext|>")
            if eos_cand is not None:
                self.eos_token_id = int(eos_cand)
        else:
            from transformers import AutoTokenizer

            self._tok = None
            self._hf_tok = AutoTokenizer.from_pretrained(str(path), padding_side="left")
            if self._hf_tok.eos_token_id is not None:
                self.eos_token_id = int(self._hf_tok.eos_token_id)

    def encode(self, text: str, max_length: int = 8192) -> List[int]:
        if self._tok is not None:
            ids = list(self._tok.encode(text, add_special_tokens=True).ids)
        else:
            assert self._hf_tok is not None
            ids = list(self._hf_tok.encode(text, add_special_tokens=True))
        if not ids or ids[-1] != self.eos_token_id:
            ids.append(self.eos_token_id)
        if len(ids) > max_length:
            ids = ids[: max_length - 1] + [self.eos_token_id]
        return ids


class Qwen3EmbeddingNPURunner:
    """AMD XDNA2 NPU runner for Qwen3-Embedding-8B (and 0.6B / 4B) with packed varlen batching."""

    def __init__(
        self,
        model_path: Path | str,
        backend: Optional[Xdna2DeliBackend] = None,
        use_npu: bool = True,
        fast_mode: bool = True,
        stream_layers: Optional[bool] = None,
        tokenizer_path: Optional[Path | str] = None,
        disk_cache_dir: Optional[Path] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.use_npu = use_npu and (backend is not None)
        self.fast_mode = fast_mode
        if self.fast_mode:
            configure_low_cpu_host(1)

        self._is_gguf = self.model_path.is_file() and self.model_path.suffix.lower() == ".gguf"

        # Auto-select streaming BOs (~150 MB RAM) when available host RAM is tight (< 6.0 GB)
        if stream_layers is None:
            avail_gb = psutil.virtual_memory().available / (1024**3)
            self.stream_layers = bool(self.use_npu and avail_gb < 6.0)
        else:
            self.stream_layers = bool(stream_layers)

        if self._is_gguf:
            self.store: DeliWeightStore | Qwen3EmbeddingGGUFWeightStore = Qwen3EmbeddingGGUFWeightStore(
                self.model_path,
                backend=backend if self.use_npu else None,
                preload_npu_bos=self.use_npu and not self.stream_layers,
                disk_cache_dir=disk_cache_dir,
                stream_layers=self.stream_layers,
            )
            cfg = self.store.config
            n_layers = int(cfg["num_hidden_layers"])
            if self.use_npu and not self.stream_layers and self.store._use_rtm2:
                self.store.fuse_projections(
                    [
                        [
                            f"model.layers.{i}.self_attn.q_proj.weight",
                            f"model.layers.{i}.self_attn.k_proj.weight",
                            f"model.layers.{i}.self_attn.v_proj.weight",
                        ]
                        for i in range(n_layers)
                    ],
                    drop_originals=True,
                )
                for i in range(n_layers):
                    self.store.fuse_glu(
                        f"model.layers.{i}.mlp.gate_proj.weight",
                        f"model.layers.{i}.mlp.up_proj.weight",
                        drop_originals=True,
                    )
        else:
            cfg_peek = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
            n_layers = int(cfg_peek["num_hidden_layers"])
            qkv_groups = [
                [
                    f"model.layers.{i}.self_attn.q_proj.weight",
                    f"model.layers.{i}.self_attn.k_proj.weight",
                    f"model.layers.{i}.self_attn.v_proj.weight",
                ]
                for i in range(n_layers)
            ]
            glu_pairs = [
                (
                    f"model.layers.{i}.mlp.gate_proj.weight",
                    f"model.layers.{i}.mlp.up_proj.weight",
                )
                for i in range(n_layers)
            ]
            self.store = DeliWeightStore(
                self.model_path,
                backend=backend if self.use_npu else None,
                preload_npu_bos=self.use_npu and not self.stream_layers,
                stream_layers=self.stream_layers,
                preload_fused_groups=qkv_groups if (self.use_npu and not self.stream_layers) else None,
                preload_glu_pairs=glu_pairs if (self.use_npu and not self.stream_layers) else None,
            )
            cfg = self.store.config

        self.vocab_size = int(cfg["vocab_size"])
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.num_heads))
        self.n_rep = self.num_heads // self.num_kv_heads
        self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
        self.max_position_embeddings = int(cfg.get("max_position_embeddings", 40960))
        self.eos_token_id = int(cfg.get("eos_token_id", 151643))
        self.attn_scaling = self.head_dim ** -0.5

        sc = self.store.scalars
        self._final_norm_w = sc["model.norm.weight"].float().contiguous()
        self._ln_in_w: List[torch.Tensor] = []
        self._ln_post_w: List[torch.Tensor] = []
        self._q_norm_w: List[Optional[torch.Tensor]] = []
        self._k_norm_w: List[Optional[torch.Tensor]] = []
        self._qkv_names: List[List[str]] = []
        self._o_names: List[str] = []
        self._gate_names: List[str] = []
        self._up_names: List[str] = []
        self._down_names: List[str] = []

        for i in range(self.num_layers):
            pfx = f"model.layers.{i}"
            self._ln_in_w.append(sc[f"{pfx}.input_layernorm.weight"].float().contiguous())
            self._ln_post_w.append(sc[f"{pfx}.post_attention_layernorm.weight"].float().contiguous())
            qn_key = f"{pfx}.self_attn.q_norm.weight"
            kn_key = f"{pfx}.self_attn.k_norm.weight"
            self._q_norm_w.append(sc[qn_key].float().contiguous() if qn_key in sc else None)
            self._k_norm_w.append(sc[kn_key].float().contiguous() if kn_key in sc else None)
            self._qkv_names.append(
                [
                    f"{pfx}.self_attn.q_proj.weight",
                    f"{pfx}.self_attn.k_proj.weight",
                    f"{pfx}.self_attn.v_proj.weight",
                ]
            )
            self._o_names.append(f"{pfx}.self_attn.o_proj.weight")
            self._gate_names.append(f"{pfx}.mlp.gate_proj.weight")
            self._up_names.append(f"{pfx}.mlp.up_proj.weight")
            self._down_names.append(f"{pfx}.mlp.down_proj.weight")

        self._inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self._rope_cos, self._rope_sin = self._build_rope_table(4096)

        self._tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else (
            self.model_path if self.model_path.is_dir() else None
        )
        self._tokenizer: Optional[Qwen3EmbeddingTokenizer] = None

    @property
    def tokenizer(self) -> Qwen3EmbeddingTokenizer:
        if self._tokenizer is None:
            src: Path | str = self._tokenizer_path if self._tokenizer_path is not None else "Qwen/Qwen3-Embedding-8B"
            self._tokenizer = Qwen3EmbeddingTokenizer(src, eos_token_id=self.eos_token_id)
        return self._tokenizer

    def _build_rope_table(self, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(length, dtype=torch.float32)
        freqs = torch.outer(pos, self._inv_freq)
        return freqs.cos().contiguous(), freqs.sin().contiguous()

    def _get_rope(self, start: int, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need = start + length
        if need > self._rope_cos.shape[0]:
            new_len = max(need, self._rope_cos.shape[0] * 2)
            self._rope_cos, self._rope_sin = self._build_rope_table(new_len)
        # Shape: [1, length, head_dim // 2]
        return self._rope_cos[start:need].unsqueeze(0), self._rope_sin[start:need].unsqueeze(0)

    def _run_layer_packed(
        self,
        h: torch.Tensor,
        layer_idx: int,
        spans: List[Tuple[int, int]],
        *,
        use_npu: bool,
        hooks: Optional[DeliHookBus],
    ) -> torch.Tensor:
        """Run one Qwen3 layer on packed 2D hidden states [M, hidden_size] with exact per-span causal SDPA."""
        M, D = h.shape
        active_hooks = None if self.fast_mode else hooks
        if active_hooks is not None:
            h = active_hooks.emit(SliceSite("layer", layer_idx, 0, "resid_pre"), h.to(torch.bfloat16)).float()

        h_norm = _rms_norm(h, self._ln_in_w[layer_idx], self.rms_norm_eps)
        q_raw, k_raw, v_raw = self.store.linear_multi(h_norm, self._qkv_names[layer_idx], use_npu=use_npu)
        q = q_raw.float().view(M, self.num_heads, self.head_dim)
        k = k_raw.float().view(M, self.num_kv_heads, self.head_dim)
        v = v_raw.float().view(M, self.num_kv_heads, self.head_dim)

        qn = self._q_norm_w[layer_idx]
        kn = self._k_norm_w[layer_idx]
        if qn is not None:
            q = _rms_norm(q, qn, self.rms_norm_eps)
        if kn is not None:
            k = _rms_norm(k, kn, self.rms_norm_eps)

        attn_out_2d = torch.empty((M, self.num_heads * self.head_dim), dtype=torch.float32)
        for s0, s1 in spans:
            L = s1 - s0
            cos_l, sin_l = self._get_rope(0, L)
            qs = _apply_rotary_halved(q[s0:s1].transpose(0, 1), cos_l, sin_l)  # [Hq, L, Dh]
            ks = _apply_rotary_halved(k[s0:s1].transpose(0, 1), cos_l, sin_l)  # [Hkv, L, Dh]
            vs = v[s0:s1].transpose(0, 1)  # [Hkv, L, Dh]
            if self.n_rep > 1:
                ks = ks.repeat_interleave(self.n_rep, dim=0)
                vs = vs.repeat_interleave(self.n_rep, dim=0)
            y = F.scaled_dot_product_attention(
                qs.unsqueeze(0), ks.unsqueeze(0), vs.unsqueeze(0), is_causal=True, scale=self.attn_scaling
            ).squeeze(0)  # [Hq, L, Dh]
            attn_out_2d[s0:s1] = y.transpose(0, 1).contiguous().view(L, -1)

        o = self.store.linear(attn_out_2d, self._o_names[layer_idx], act_mode=0, use_npu=use_npu).float()
        if active_hooks is not None:
            o = active_hooks.emit(SliceSite("layer", layer_idx, 0, "attn_out"), o.to(torch.bfloat16)).float()

        h = h + o
        if active_hooks is not None:
            h = active_hooks.emit(SliceSite("layer", layer_idx, 0, "resid_mid"), h.to(torch.bfloat16)).float()

        h_mlp_in = _rms_norm(h, self._ln_post_w[layer_idx], self.rms_norm_eps)
        if use_npu and self.store._use_rtm2:
            glu = self.store.linear_glu(h_mlp_in, self._gate_names[layer_idx], self._up_names[layer_idx], use_npu=True)
        else:
            gate, up = self.store.linear_multi(
                h_mlp_in, [self._gate_names[layer_idx], self._up_names[layer_idx]], act_modes=[2, 0], use_npu=use_npu
            )
            glu = gate.float() * up.float()

        mlp_out = self.store.linear(glu, self._down_names[layer_idx], act_mode=0, use_npu=use_npu).float()
        if active_hooks is not None:
            mlp_out = active_hooks.emit(SliceSite("layer", layer_idx, 0, "mlp_out"), mlp_out.to(torch.bfloat16)).float()

        h = h + mlp_out
        if active_hooks is not None:
            h = active_hooks.emit(SliceSite("layer", layer_idx, 0, "resid_post"), h.to(torch.bfloat16)).float()
        return h

    @torch.no_grad()
    def _forward_long_sequence(
        self,
        ids: List[int],
        *,
        chunk_size: int = 512,
        use_npu: bool,
        hooks: Optional[DeliHookBus],
    ) -> torch.Tensor:
        """Exact causal KV-cached chunked forward for a single long document (>512 tokens) -> last hidden [D]."""
        L = len(ids)
        kv_k: List[List[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        kv_v: List[List[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        last_h: Optional[torch.Tensor] = None
        active_hooks = None if self.fast_mode else hooks

        for pos0 in range(0, L, chunk_size):
            pos1 = min(pos0 + chunk_size, L)
            S = pos1 - pos0
            tok_t = torch.tensor(ids[pos0:pos1], dtype=torch.long)
            h = self.store.embed(tok_t).float()  # [S, D]
            cos_s, sin_s = self._get_rope(pos0, S)

            for layer_idx in range(self.num_layers):
                if active_hooks is not None:
                    h = active_hooks.emit(SliceSite("layer", layer_idx, 0, "resid_pre"), h.to(torch.bfloat16)).float()
                h_norm = _rms_norm(h, self._ln_in_w[layer_idx], self.rms_norm_eps)
                q_raw, k_raw, v_raw = self.store.linear_multi(h_norm, self._qkv_names[layer_idx], use_npu=use_npu)
                q = q_raw.float().view(S, self.num_heads, self.head_dim)
                k = k_raw.float().view(S, self.num_kv_heads, self.head_dim)
                v = v_raw.float().view(S, self.num_kv_heads, self.head_dim)
                qn = self._q_norm_w[layer_idx]
                kn = self._k_norm_w[layer_idx]
                if qn is not None:
                    q = _rms_norm(q, qn, self.rms_norm_eps)
                if kn is not None:
                    k = _rms_norm(k, kn, self.rms_norm_eps)

                qs = _apply_rotary_halved(q.transpose(0, 1), cos_s, sin_s)  # [Hq, S, Dh]
                ks = _apply_rotary_halved(k.transpose(0, 1), cos_s, sin_s)  # [Hkv, S, Dh]
                vs = v.transpose(0, 1)  # [Hkv, S, Dh]
                kv_k[layer_idx].append(ks.to(torch.bfloat16) if use_npu else ks)
                kv_v[layer_idx].append(vs.to(torch.bfloat16) if use_npu else vs)

                k_all = torch.cat(kv_k[layer_idx], dim=1).float()
                v_all = torch.cat(kv_v[layer_idx], dim=1).float()
                if self.n_rep > 1:
                    k_all = k_all.repeat_interleave(self.n_rep, dim=0)
                    v_all = v_all.repeat_interleave(self.n_rep, dim=0)

                total_k = k_all.shape[1]
                if pos0 == 0:
                    y = F.scaled_dot_product_attention(
                        qs.unsqueeze(0), k_all.unsqueeze(0), v_all.unsqueeze(0), is_causal=True, scale=self.attn_scaling
                    ).squeeze(0)
                else:
                    q_pos = torch.arange(pos0, pos1)
                    k_pos = torch.arange(0, total_k)
                    mask = (q_pos[:, None] >= k_pos[None, :]).unsqueeze(0).unsqueeze(0)
                    y = F.scaled_dot_product_attention(
                        qs.unsqueeze(0), k_all.unsqueeze(0), v_all.unsqueeze(0), attn_mask=mask, scale=self.attn_scaling
                    ).squeeze(0)
                attn_2d = y.transpose(0, 1).contiguous().view(S, -1)
                o = self.store.linear(attn_2d, self._o_names[layer_idx], act_mode=0, use_npu=use_npu).float()
                h = h + o
                h_mlp_in = _rms_norm(h, self._ln_post_w[layer_idx], self.rms_norm_eps)
                if use_npu and self.store._use_rtm2:
                    glu = self.store.linear_glu(h_mlp_in, self._gate_names[layer_idx], self._up_names[layer_idx], use_npu=True)
                else:
                    gate, up = self.store.linear_multi(
                        h_mlp_in, [self._gate_names[layer_idx], self._up_names[layer_idx]], act_modes=[2, 0], use_npu=use_npu
                    )
                    glu = gate.float() * up.float()
                h = h + self.store.linear(glu, self._down_names[layer_idx], act_mode=0, use_npu=use_npu).float()
            last_h = h[-1]

        assert last_h is not None
        out = _rms_norm(last_h.unsqueeze(0), self._final_norm_w, self.rms_norm_eps).squeeze(0)
        if active_hooks is not None:
            out = active_hooks.emit(SliceSite("final_norm", -1, 0, "final_norm"), out.to(torch.bfloat16)).float()
        return out

    @torch.no_grad()
    def embed_token_ids(
        self,
        token_id_lists: Sequence[List[int]],
        *,
        dimensions: Optional[int] = None,
        normalize: bool = True,
        pack_max_tokens: int = 512,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> Tuple[torch.Tensor, Qwen3EmbedStats]:
        """Embed pre-tokenized ID lists -> (FP32 tensor [N, dim], stats) via packed varlen XDNA2 batching."""
        t0 = time.perf_counter()
        npu = self.use_npu if use_npu is None else use_npu
        active_hooks = None if self.fast_mode else hooks
        n_texts = len(token_id_lists)
        out_dim = self.hidden_size if dimensions is None else min(int(dimensions), self.hidden_size)
        if n_texts == 0:
            return torch.empty((0, out_dim), dtype=torch.float32), Qwen3EmbedStats(0, 0, 0, out_dim, 0.0)

        st0 = self.store.backend.stats() if (npu and self.store.backend is not None) else None
        pooled = torch.empty((n_texts, self.hidden_size), dtype=torch.float32)
        total_tokens = sum(len(seq) for seq in token_id_lists)
        packed_chunks = 0

        # Separate long sequences (> pack_max_tokens) from packable sequences
        packable: List[Tuple[int, List[int]]] = []
        long_seqs: List[Tuple[int, List[int]]] = []
        for idx, seq in enumerate(token_id_lists):
            if len(seq) > pack_max_tokens:
                long_seqs.append((idx, seq))
            else:
                packable.append((idx, seq))

        # Greedily bin-pack short/normal sequences into M <= pack_max_tokens chunks (ZERO pad waste!)
        cur_indices: List[int] = []
        cur_ids: List[int] = []
        cur_spans: List[Tuple[int, int]] = []

        def _flush_chunk() -> None:
            nonlocal packed_chunks
            if not cur_indices:
                return
            packed_chunks += 1
            ids_t = torch.tensor(cur_ids, dtype=torch.long)
            h = self.store.embed(ids_t).float()  # [M, hidden_size]
            for layer_idx in range(self.num_layers):
                h = self._run_layer_packed(h, layer_idx, cur_spans, use_npu=npu, hooks=active_hooks)
            last_idx = torch.tensor([e - 1 for _, e in cur_spans], dtype=torch.long)
            last_h = _rms_norm(h[last_idx], self._final_norm_w, self.rms_norm_eps)
            if active_hooks is not None:
                last_h = active_hooks.emit(SliceSite("final_norm", -1, 0, "final_norm"), last_h.to(torch.bfloat16)).float()
            for row_i, orig_idx in enumerate(cur_indices):
                pooled[orig_idx] = last_h[row_i]
            cur_indices.clear()
            cur_ids.clear()
            cur_spans.clear()

        for orig_idx, seq in packable:
            if cur_ids and len(cur_ids) + len(seq) > pack_max_tokens:
                _flush_chunk()
            s0 = len(cur_ids)
            cur_ids.extend(seq)
            cur_spans.append((s0, len(cur_ids)))
            cur_indices.append(orig_idx)
        _flush_chunk()

        for orig_idx, seq in long_seqs:
            packed_chunks += (len(seq) + pack_max_tokens - 1) // pack_max_tokens
            pooled[orig_idx] = self._forward_long_sequence(seq, chunk_size=pack_max_tokens, use_npu=npu, hooks=active_hooks)

        if out_dim < self.hidden_size:
            pooled = pooled[:, :out_dim].contiguous()
        if normalize:
            pooled = F.normalize(pooled, p=2, dim=-1)

        elapsed_s = time.perf_counter() - t0
        npu_ops = 0
        if st0 is not None and self.store.backend is not None:
            st1 = self.store.backend.stats()
            npu_ops = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])

        return pooled, Qwen3EmbedStats(
            num_texts=n_texts,
            total_tokens=total_tokens,
            packed_chunks=packed_chunks,
            dim=out_dim,
            elapsed_s=elapsed_s,
            npu_dispatches=npu_ops,
        )

    @torch.no_grad()
    def embed(
        self,
        texts: Sequence[str] | str,
        *,
        instruct: Optional[str] = None,
        dimensions: Optional[int] = None,
        normalize: bool = True,
        max_length: int = 8192,
        pack_max_tokens: int = 512,
        use_npu: Optional[bool] = None,
        hooks: Optional[DeliHookBus] = None,
    ) -> Tuple[torch.Tensor, Qwen3EmbedStats]:
        """Embed one or more strings on AMD XDNA2 NPU -> (FP32 embeddings [N, dim], stats)."""
        if isinstance(texts, str):
            text_list = [texts]
        else:
            text_list = list(texts)
        if instruct:
            text_list = [format_qwen3_instruct(instruct, t) for t in text_list]
        tok = self.tokenizer
        id_lists = [tok.encode(t, max_length=max_length) for t in text_list]
        return self.embed_token_ids(
            id_lists,
            dimensions=dimensions,
            normalize=normalize,
            pack_max_tokens=pack_max_tokens,
            use_npu=use_npu,
            hooks=hooks,
        )

    @torch.no_grad()
    def embed_theta_lape(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        dim: int = 512,
        pack_max_tokens: int = 512,
        use_npu: Optional[bool] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Qwen3EmbedStats]:
        """Generate exact Theta LAPE conditioning vectors for every floating-point tensor in a state_dict."""
        keys: List[str] = []
        prompts: List[str] = []
        for k, v in state_dict.items():
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0:
                keys.append(k)
                prompts.append(THETA_LAYER_PROMPT + theta_layer_string(k, tuple(v.shape)))
        vecs, stats = self.embed(
            prompts,
            dimensions=dim,
            normalize=True,
            pack_max_tokens=pack_max_tokens,
            use_npu=use_npu,
        )
        return {k: vecs[i] for i, k in enumerate(keys)}, stats

    @torch.no_grad()
    def embed_theta_description(
        self,
        description_text: str,
        *,
        dim: int = 512,
        use_npu: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Qwen3EmbedStats]:
        """Generate a normalized 512-dim Theta description conditioning vector on AMD XDNA2 NPU."""
        vecs, stats = self.embed([description_text], dimensions=dim, normalize=True, use_npu=use_npu)
        return vecs[0], stats

    def close(self) -> None:
        self.store.close()
