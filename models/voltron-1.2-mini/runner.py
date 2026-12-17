"""Voltron local CPU reference and experimental XDNA2 projection bridge.
Run serially. No CUDA, downloads, or fallback from a failed NPU dispatch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REV = '431f1a60399517f28948114cc4e4655f73cda537'
INJECTIONS = [2, 6, 10, 14, 18, 22]


def verify_snapshot(directory, manifest):
    directory = Path(directory).resolve()
    manifest = json.loads(Path(manifest).read_text(encoding='utf-8'))
    if manifest['revision'] != REV or manifest['repo'] != 'Akahsizrr/voltron-1.2-mini':
        raise ValueError('unexpected snapshot identity')
    files = manifest['files']
    for name, expected in files.items():
        p = directory / name
        if not p.is_file() or p.stat().st_size != expected['bytes']:
            raise ValueError(f'missing or wrong size: {name}')
        with p.open('rb') as f:
            got = hashlib.file_digest(f, 'sha256').hexdigest()
        if got != expected['sha256']:
            raise ValueError(f'hash mismatch: {name}')
    extra = [str(p.relative_to(directory)).replace('\\', '/') for p in directory.rglob('*.py')
             if str(p.relative_to(directory)).replace('\\', '/') not in files]
    if extra:
        raise ValueError(f'unlisted Python files: {extra}')
    return len(files)


class ProjectionBridge:
    """Retain original CPU parameters and temporarily redirect Linear.forward.
    Uses the repo's RTM2 Q4_K packer; host convolutions, attention, norms and
    Engram stay intact. Large output heads are row-chunked. No silent fallback.
    """
    def __init__(self, backend, chunk_rows=8192):
        if not backend.has_rtm2:
            raise RuntimeError('mm_rtm2_glu unavailable')
        if chunk_rows <= 0 or chunk_rows > 32768 or chunk_rows % 512:
            raise ValueError('chunk_rows must be a multiple of 512, <=32768')
        self.backend, self.chunk_rows = backend, chunk_rows
        self.originals, self.buffers, self.names, self.skipped = [], [], [], []
        self.calls = self.packed_bytes = 0

    def attach(self, name, module):
        if type(module) is not nn.Linear:
            return False
        n, k = module.weight.shape
        if module.weight.device.type != 'cpu' or k % 256 or not 0 < k <= 12288 or n < 512:
            self.skipped.append(name)
            return False
        if any(m is module for m, _, _ in self.originals):
            return False
        parts = []
        for r in range(0, n, self.chunk_rows):
            w = module.weight[r:r+self.chunk_rows].detach().float().contiguous()
            nr = w.shape[0]
            npad = (nr + 511) // 512 * 512
            packed = self.backend.pack_q4k_from_fp32(w, npad, k)
            if packed.size != (npad // 32) * (k // 256) * 4736:
                raise RuntimeError('unexpected Q4_K layout')
            bo = self.backend.alloc_u8(packed.size)
            self.buffers.append(bo)
            bo.copy_from(packed)
            self.packed_bytes += packed.size
            parts.append((bo, nr, npad))

        def forward(x):
            if x.device.type != 'cpu' or x.shape[-1] != k or not x.is_floating_point():
                raise ValueError('expected CPU floating activation with matching K')
            if x.numel() == 0:
                return x.new_empty((*x.shape[:-1], n))
            a = x.reshape(-1, k).to(torch.bfloat16).contiguous()
            ys = []
            for bo, nr, npad in parts:
                y = self.backend.linear_multi_rtm2(a, [(bo, npad, 0)], k)[0]
                if y.shape != (a.shape[0], npad):
                    raise RuntimeError('unexpected RTM2 output shape')
                self.calls += 1
                ys.append(y[:, :nr])
            out = torch.cat(ys, dim=-1).reshape(*x.shape[:-1], n).to(x.dtype)
            if module.bias is not None:
                out = out + module.bias.to(x.dtype)
            return out

        self.originals.append((module, 'forward' in module.__dict__, module.__dict__.get('forward')))
        module.forward = forward
        self.names.append(name)
        return True

    def install(self, model, scope='layers', limit=None):
        if scope not in ('layers', 'head', 'all') or (limit is not None and limit < 1):
            raise ValueError('invalid projection scope or limit')
        candidates = []
        if scope in ('layers', 'all'):
            for i, layer in enumerate(model.model.layers):
                candidates.extend((f'model.layers.{i}.{n}', m) for n, m in layer.named_modules()
                                  if type(m) is nn.Linear and '_voltron' not in n and 'ngram' not in n)
        if scope in ('head', 'all'):
            candidates.append(('lm_head', model.lm_head))
        for name, module in candidates:
            if limit is not None and len(self.names) >= limit:
                break
            self.attach(name, module)
        if not self.names:
            raise RuntimeError('no eligible projections installed')
        return self

    def close(self):
        for module, had_attr, prior in reversed(self.originals):
            if had_attr:
                module.forward = prior
            else:
                del module.forward
        self.originals.clear()
        for bo in reversed(self.buffers):
            bo.close()
        self.buffers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_model(directory):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    directory = Path(directory).resolve()
    sys.path.insert(0, str(directory))
    # The CPU path requires the PyTorch convolution implementation.
    sys.modules['triton'] = None
    from voltron_ngram import load_ngram_mmap_dir, reset_ngram_caches
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16,
                device_map='cpu', local_files_only=True, trust_remote_code=True).eval()
    for name, mod in list(sys.modules.items()):
        if name.endswith('lfm3_conv') and mod is not None:
            setattr(mod, 'HAS_TRITON_CONV', False)
    ples = load_ngram_mmap_dir(model, str(directory / 'ngram_mmap'), table_device='cpu')
    if len(ples) != 6 or sorted(p.inject_layer for p in ples) != INJECTIONS:
        raise RuntimeError('unexpected Engram injection layout')
    if model.config.hidden_size != 2048 or len(model.model.layers) != 24:
        raise RuntimeError('unexpected backbone layout')
    if any(p.device.type != 'cpu' for p in list(model.parameters()) + list(model.buffers())):
        raise RuntimeError('non-CPU model tensor')
    return tokenizer, model, reset_ngram_caches


@torch.inference_mode()
def trace(model, reset, ids, steps, chunk, forced=None, eos=()):
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0 or min(steps, chunk) < 1:
        raise ValueError('expected nonempty B=1 prompt, positive steps/chunk')
    if forced is not None and len(forced) < steps - 1:
        raise ValueError('insufficient forced continuation')
    reset(model)
    t0 = time.perf_counter()
    past = None
    for s in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, s:s+chunk], past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        if past is None:
            raise RuntimeError('model did not return cache')
    prefill = time.perf_counter() - t0
    logits, tokens = [], []
    t1 = time.perf_counter()
    for i in range(steps):
        z = out.logits[0, -1].float().cpu().clone()
        if not torch.isfinite(z).all():
            raise RuntimeError('nonfinite logits')
        logits.append(z)
        token = int(z.argmax())
        tokens.append(token)
        if i + 1 == steps or (forced is None and token in eos):
            break
        next_id = token if forced is None else forced[i]
        out = model(input_ids=torch.tensor([[next_id]], dtype=torch.long), past_key_values=past,
                    use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        if past is None:
            raise RuntimeError('model did not return decode cache')
    decode = time.perf_counter() - t1
    return dict(tokens=tokens, prefill_s=prefill, decode_s=decode,
                prefill_tps=ids.shape[1]/max(prefill, 1e-9),
                decode_tps=(len(tokens)-1)/max(decode, 1e-9)), torch.stack(logits)


def parity(ref, got):
    if ref.shape != got.shape:
        raise ValueError('unequal paired trace shapes')
    p, q = ref.float().log_softmax(-1), got.float().log_softmax(-1)
    return dict(mean_cosine=float(F.cosine_similarity(ref, got, dim=-1).mean()),
                mean_kl=float((p.exp()*(p-q)).sum(-1).mean()),
                top1_matches=int((ref.argmax(-1)==got.argmax(-1)).sum()), steps=ref.shape[0],
                max_abs=float((ref-got).abs().max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['verify', 'cpu', 'xdna2', 'parity'])
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--trust-local-code', action='store_true')
    p.add_argument('--prompt', default='Return only the integer: 17 times 23.')
    p.add_argument('--tokens', type=int, default=16)
    p.add_argument('--chunk', type=int, default=512)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--scope', choices=['layers', 'head', 'all'], default='layers')
    p.add_argument('--max-projections', type=int)
    p.add_argument('--flm-dir', type=Path)
    p.add_argument('--bridge-dll', type=Path)
    p.add_argument('--pmode', choices=['turbo', 'performance', 'default'])
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if min(a.tokens, a.chunk, a.threads) < 1:
        p.error('tokens, chunk, threads must be positive')
    t0 = time.perf_counter()
    count = verify_snapshot(a.model_dir, HERE / 'snapshot.json')
    report = dict(revision=REV, verified_files=count, verification_s=time.perf_counter()-t0, mode=a.mode)
    if a.mode != 'verify':
        if not a.trust_local_code:
            p.error('review the pinned snapshot code, then pass --trust-local-code')
        torch.set_num_threads(a.threads)
        t0 = time.perf_counter()
        tokenizer, model, reset = load_model(a.model_dir)
        report['load_s'] = time.perf_counter()-t0
        messages = [{'role':'user','content':a.prompt}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)['input_ids']
        e = model.generation_config.eos_token_id
        eos = tuple(e if isinstance(e, list) else [e]) if e is not None else ()
        report.update(prompt_tokens=ids.shape[1], scope=a.scope, torch_version=str(torch.__version__))
        if a.mode in ('cpu', 'parity'):
            base, ref = trace(model, reset, ids, a.tokens, a.chunk, eos=eos)
            report['cpu'] = dict(base, text=tokenizer.decode(base['tokens']))
            # Same teacher-forced prefix, one-shot vs chunked prefill.
            _, full = trace(model, reset, ids, len(base['tokens']), ids.shape[1], forced=base['tokens'])
            report['cpu_chunk_parity'] = parity(full, ref)
        if a.mode in ('xdna2', 'parity'):
            sys.path.insert(0, str(HERE.parents[1] / 'shared' / 'xdna2-deli-engine'))
            from npu_deli.xdna2_backend import Xdna2DeliBackend
            kwargs = dict(pmode=a.pmode)
            if a.flm_dir: kwargs['flm_dir'] = a.flm_dir
            if a.bridge_dll: kwargs['bridge_dll'] = a.bridge_dll
            backend = Xdna2DeliBackend(**kwargs)
            try:
                t0 = time.perf_counter()
                with ProjectionBridge(backend) as bridge:
                    bridge.install(model, a.scope, a.max_projections)
                    report.update(pack_s=time.perf_counter()-t0, projections=bridge.names,
                                  skipped=bridge.skipped, packed_bytes=bridge.packed_bytes)
                    before = backend.stats()
                    if a.mode == 'parity':
                        _, got = trace(model, reset, ids, len(base['tokens']), a.chunk, forced=base['tokens'])
                        report['paired_cpu_npu'] = parity(ref, got)
                    run, _ = trace(model, reset, ids, a.tokens, a.chunk, eos=eos)
                    after = backend.stats()
                    report['npu'] = dict(run, text=tokenizer.decode(run['tokens']), projection_calls=bridge.calls,
                                         dispatch_delta={k:after[k]-before[k] for k in before})
                    if report['npu']['dispatch_delta'].get('mm_calls',0) <= 0:
                        raise RuntimeError('no NPU matrix dispatch recorded')
            finally:
                backend.close()
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
