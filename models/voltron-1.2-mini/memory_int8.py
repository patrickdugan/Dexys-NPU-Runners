"""Experimental host INT8 lookup. Keep the upstream hash/history implementation."""
from __future__ import annotations

import weakref
import torch
from torch import nn


class RowInt8Table(nn.Module):
    """Inference-only CPU replacement for an nn.Embedding called as table(ids).

    ``weight`` is a zero-element metadata buffer for upstream device/dtype
    queries, never a dense dequantization. Code indexing weight directly is
    unsupported. The installation probe checks the original forward path.
    FP32 row scales avoid the FP16 underflow in very small rows.
    """
    def __init__(self, table: nn.Embedding, chunk_rows=4096):
        super().__init__()
        w = table.weight.detach()
        if (type(table) is not nn.Embedding or w.device.type != 'cpu'
                or w.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or table.max_norm is not None or chunk_rows < 1):
            raise ValueError('expected ordinary CPU embedding and positive chunk size')
        self.num_embeddings, self.embedding_dim = w.shape
        self.padding_idx = table.padding_idx
        self.register_buffer('weight', torch.empty(0, dtype=w.dtype), persistent=False)
        self.register_buffer('q', torch.empty(w.shape, dtype=torch.int8))
        self.register_buffer('scale', torch.empty((w.shape[0], 1), dtype=torch.float32))
        with torch.no_grad():
            for start in range(0, w.shape[0], chunk_rows):
                block = w[start:start+chunk_rows].float()
                if not torch.isfinite(block).all():
                    raise ValueError('nonfinite memory table')
                peak = block.abs().amax(dim=-1, keepdim=True)
                scale = (peak / 127).clamp_min(torch.finfo(torch.float32).tiny)
                scale = torch.where(peak == 0, torch.ones_like(scale), scale)
                self.q[start:start+len(block)] = (block / scale).round().clamp(-127, 127).to(torch.int8)
                self.scale[start:start+len(block)] = scale
        self.eval()

    def forward(self, ids):
        if ids.device.type != 'cpu' or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError('lookup expects integer CPU indices')
        if ids.numel() and (ids.min() < 0 or ids.max() >= self.num_embeddings):
            raise IndexError('embedding index out of range')
        return (self.q[ids].float() * self.scale[ids]).to(self.weight.dtype)

    @property
    def storage_bytes(self):
        return self.q.numel() * self.q.element_size() + self.scale.numel() * self.scale.element_size()


def _probe(embed, table, cases):
    calls = []
    def capture(_mod, args):
        calls.append(args[0].detach().cpu().clone())
    handle = table.register_forward_pre_hook(capture)
    out = []
    try:
        with torch.inference_mode():
            for ids, history in cases:
                calls.clear()
                value, next_history = embed(ids, tok_hist=history)
                if not calls or not torch.isfinite(value).all():
                    raise RuntimeError('unsupported embedding path or nonfinite lookup')
                out.append((value.float().clone(), next_history.clone(), tuple(calls)))
    finally:
        handle.remove()
    return out


def install_int8(embed, cases, chunk_rows=4096, max_relative_rmse=.02):
    """Replace one table after native hash/history and lookup comparisons.

    A failure restores the original table for this layer. No original module
    or bound method is retained by the replacement. Callers must discard the
    entire model after a failure during multi-layer conversion.
    """
    if not cases or not 0 < max_relative_rmse < 1:
        raise ValueError('missing probe cases or invalid error limit')
    old = embed.table
    old_bytes = old.weight.numel() * old.weight.element_size()
    original = _probe(embed, old, cases)
    new = RowInt8Table(old, chunk_rows)
    if new.storage_bytes >= old_bytes:
        raise ValueError('INT8 layout would not save storage')
    embed.table = new
    try:
        converted = _probe(embed, new, cases)
        ratios = []
        positions = 0
        for (a, ah, ai), (b, bh, bi) in zip(original, converted):
            if (a.shape != b.shape or not torch.equal(ah, bh) or len(ai) != len(bi)
                    or any(not torch.equal(x, y) for x, y in zip(ai, bi))):
                raise RuntimeError('hash-address/history parity failed')
            if not torch.isfinite(b).all():
                raise RuntimeError('nonfinite quantized lookup')
            rms = (a-b).square().mean().sqrt()
            scale = a.square().mean().sqrt()
            ratio = float(rms / scale.clamp_min(1e-30))
            if ratio > max_relative_rmse:
                raise RuntimeError(f'lookup relative RMSE {ratio} exceeds limit')
            ratios.append(ratio)
            positions += sum(x.numel() for x in ai)
    except BaseException:
        embed.table = old
        raise
    ref = weakref.ref(old.weight)
    del old
    return dict(old_bytes=old_bytes, int8_bytes=new.storage_bytes,
                saved_bytes=old_bytes-new.storage_bytes, compared_addresses=positions,
                probe_count=len(cases), max_relative_rmse=max(ratios),
                original_parameter_released=(ref() is None))


def native_cases(embed, vocab_size):
    """Fixed boundary, short-prefill, continuation and batch probes."""
    if vocab_size < 32:
        raise ValueError('unexpected vocabulary')
    g = torch.Generator().manual_seed(20261208)
    seq = torch.randint(0, vocab_size, (2, 19), generator=g)
    seq[:, 3] = embed.eos_token_id
    if embed.pad_token_id is not None:
        seq[:, 7] = embed.pad_token_id
    h = embed.context_len
    return [(seq[:, :1], None), (seq[:, :2], None), (seq, None),
            (seq[:, 9:10], seq[:, max(0, 9-h):9]),
            (seq[:, 10:], seq[:, max(0, 10-h):10])]


def quantize_all(model, ples, chunk_rows=4096):
    """Convert one table at a time; raise on any unsupported native behavior."""
    results = []
    for ple in ples:
        row = install_int8(ple.embed, native_cases(ple.embed, model.config.vocab_size), chunk_rows)
        row['inject_layer'] = ple.inject_layer
        results.append(row)
    return dict(layers=results, saved_bytes=sum(r['saved_bytes'] for r in results))
