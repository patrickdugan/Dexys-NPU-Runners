"""Paired BF16/INT8 host-memory x CPU/XDNA2 development benchmark."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch

HERE = Path(__file__).resolve().parent


def runtime_fingerprint():
    paths = {name: HERE/name for name in ("runner.py", "memory_int8.py", "matrix_bench.py", "snapshot.json")}
    paths["xdna2_backend.py"] = HERE.parents[1]/"shared"/"xdna2-deli-engine"/"npu_deli"/"xdna2_backend.py"
    return {"files": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},
            "torch": str(torch.__version__), "transformers": importlib.metadata.version("transformers")}


def roster(n):
    if not 1 <= n <= 32:
        raise ValueError('roots must be 1..32')
    rng = random.Random(20261208)
    rows = []
    for i in range(n):
        a, b = rng.randrange(10, 100), rng.randrange(10, 100)
        d = i % 4
        if d == 0:
            prompt, gold = f'What is {a} + {b}?', a+b
        elif d == 1:
            prompt, gold = f'What is ({a} * {b}) modulo 97?', a*b % 97
        elif d == 2:
            p = list(range(8)); rng.shuffle(p); j = a % 8; k = b % 5 + 1; gold = j
            for _ in range(k): gold = p[gold]
            prompt = f'Zero-indexed successor list {p}. From {j}, follow exactly {k} edges. Final index?'
        else:
            prompt = f'Records: KEY-X={b}; KEY-Q={a}; KEY-Z={a+b}. What is KEY-Q?'
            gold = a
        prompt += ' Output only the integer.'
        rows.append(dict(id=f'vnp02-{i:02d}', domain=d, prompt=prompt, gold=gold,
                         prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    return rows


def correct(text, gold):
    s = text.strip()
    return bool(re.fullmatch(r'[+-]?\d{1,12}', s)) and int(s) == gold


def process_sample():
    import psutil
    p = psutil.Process()
    t = p.cpu_times()
    return dict(rss_bytes=p.memory_info().rss, cpu_seconds=t.user+t.system,
                available_ram_bytes=psutil.virtual_memory().available)


def gpu_sample():
    """Best-effort visibility; absence from WDDM process list is not proof of zero VRAM."""
    try:
        p = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        if p.returncode:
            return dict(status='query_failed', returncode=p.returncode)
        rows = [r.split(',', 1) for r in p.stdout.splitlines() if ',' in r]
        matched = [v.strip() for pid, v in rows if pid.strip() == str(os.getpid())]
        return dict(status='process_list_available', own_process_entries_mib=matched,
                    absence_is_not_zero_vram_proof=True)
    except (OSError, subprocess.TimeoutExpired) as e:
        return dict(status=type(e).__name__)


def aggregate(rows):
    total = len(rows)
    paired = [r['paired'] for r in rows if 'paired' in r]
    return dict(roots=total, strict_solves=sum(r['correct'] for r in rows),
                capped=sum(r['capped'] for r in rows),
                mean_prefill_tps=sum(r['greedy']['prefill_tps'] for r in rows)/total,
                mean_decode_tps=sum(r['greedy']['decode_tps'] for r in rows)/total,
                mean_paired_kl=sum(x['mean_kl'] for x in paired)/len(paired) if paired else None,
                paired_top1=sum(x['top1_matches'] for x in paired)/sum(x['steps'] for x in paired) if paired else None,
                greedy_exact=sum(r.get('greedy_exact', False) for r in rows) if paired else None)


def run_arm(model, reset, tokenizer, cases, steps, chunk, eos, trace, parity, reference=None, backend=None):
    rows, logits = [], []
    initial = process_sample()
    before = backend.stats() if backend else None
    for i, (row, ids) in enumerate(cases):
        if reference is None:
            run, z = trace(model, reset, ids, steps, chunk, eos=eos)
        else:
            baseline, baseline_z = reference[i]
            _, z = trace(model, reset, ids, len(baseline['tokens']), chunk, forced=baseline['tokens'])
            run, _ = trace(model, reset, ids, steps, chunk, eos=eos)
        text = tokenizer.decode(run['tokens'], skip_special_tokens=True)
        rec = dict(id=row['id'], domain=row['domain'], prompt_sha256=row['prompt_sha256'],
                   gold=row['gold'], prompt_tokens=ids.shape[1], greedy=run,
                   response=text, correct=correct(text, row['gold']),
                   capped=len(run['tokens']) == steps and run['tokens'][-1] not in eos)
        if reference is not None:
            rec['paired'] = parity(baseline_z, z)
            rec['greedy_exact'] = run['tokens'] == baseline['tokens']
        rows.append(rec); logits.append((run, z))
    result = dict(rows=rows, summary=aggregate(rows), process_before=initial, process_after=process_sample())
    if backend:
        after = backend.stats()
        delta = {k:after[k]-before[k] for k in before}
        result['native_dispatch_delta'] = delta
        if delta.get('mm_calls', 0) <= 0:
            raise RuntimeError('no native matrix dispatch in requested NPU arm')
    return result, logits


def prefix_reference(model, reset, ids, forced, steps):
    """Independently reset and recompute complete prefixes with cache disabled."""
    result = []
    with torch.inference_mode():
        for i in range(steps):
            reset(model)
            prefix = torch.cat([ids, torch.tensor([forced[:i]], dtype=torch.long)], 1)
            out = model(input_ids=prefix, use_cache=False, logits_to_keep=1)
            z = out.logits[0, -1].float().cpu().clone()
            if not torch.isfinite(z).all(): raise RuntimeError('nonfinite uncached logits')
            result.append(z)
    return torch.stack(result)


def main():
    from runner import REV, verify_snapshot, load_model, trace, parity, ProjectionBridge
    from memory_int8 import quantize_all
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--trust-local-code', action='store_true', required=True)
    p.add_argument('--roots', type=int, default=8)
    p.add_argument('--tokens', type=int, default=16)
    p.add_argument('--chunk', type=int, default=32)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--xdna2', action='store_true')
    p.add_argument('--scope', choices=['layers','head','all'], default='layers')
    p.add_argument('--max-projections', type=int, default=1)
    p.add_argument('--flm-dir', type=Path)
    p.add_argument('--bridge-dll', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if min(a.tokens, a.chunk, a.threads) < 1 or a.max_projections < 0:
        p.error('invalid budgets; max-projections=0 means all')
    roots = roster(a.roots)
    torch.set_num_threads(a.threads)
    report = dict(schema='voltron-npu-02/matrix-v1', revision=REV, torch=str(torch.__version__),
                  roots=a.roots, tokens=a.tokens, chunk=a.chunk, scope=a.scope,
                  max_projections=a.max_projections, xdna2_requested=a.xdna2,
                  status='running', arms={}, process_start=process_sample(), gpu_start=gpu_sample())
    def save():
        a.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.out.with_suffix(a.out.suffix+'.tmp')
        tmp.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        tmp.replace(a.out)
    backend = None
    try:
        report['runtime_fingerprint'] = runtime_fingerprint()
        report['verified_files'] = verify_snapshot(a.model_dir, HERE/'snapshot.json'); save()
        t = time.perf_counter(); tokenizer, model, reset = load_model(a.model_dir)
        report['load_seconds'] = time.perf_counter()-t
        from voltron_ngram import get_ngram_modules
        ples = get_ngram_modules(model)
        if ples is None or len(ples) != 6: raise RuntimeError('six memory layers required')
        cases = []
        for row in roots:
            prompt = tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],
                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)['input_ids']
            cases.append((row, ids))
        e = model.generation_config.eos_token_id
        eos = tuple(e if isinstance(e, (tuple,list)) else [e]) if e is not None else ()
        def arm(name, ref=None, native=None):
            result, z = run_arm(model, reset, tokenizer, cases, a.tokens, a.chunk, eos, trace, parity, ref, native)
            report['arms'][name] = result; save(); return z
        ref = arm('cpu_bf16')
        ids = cases[0][1]; run, ref_z = ref[0]; n = min(4, len(run['tokens']))
        _, full = trace(model, reset, ids, n, ids.shape[1], forced=run['tokens'])
        report['cpu_chunk_parity'] = parity(ref_z[:n], full)
        report['cpu_uncached_prefix_parity'] = parity(ref_z[:n], prefix_reference(model, reset, ids, run['tokens'], n)); save()
        def convert():
            before = process_sample(); t = time.perf_counter()
            result = quantize_all(model, ples)
            report['memory_conversion'] = dict(result, seconds=time.perf_counter()-t,
                                               before=before, after=process_sample()); save()
        if a.xdna2:
            sys.path.insert(0, str(HERE.parents[1]/'shared'/'xdna2-deli-engine'))
            from npu_deli.xdna2_backend import Xdna2DeliBackend
            kwargs = dict(pmode=None)
            if a.flm_dir: kwargs['flm_dir'] = a.flm_dir
            if a.bridge_dll: kwargs['bridge_dll'] = a.bridge_dll
            backend = Xdna2DeliBackend(**kwargs)
            with ProjectionBridge(backend) as bridge:
                t = time.perf_counter(); bridge.install(model, a.scope, a.max_projections or None)
                report['projection_install'] = dict(seconds=time.perf_counter()-t, names=bridge.names,
                                skipped=bridge.skipped, packed_bytes=bridge.packed_bytes); save()
                arm('npu_bf16', ref, backend)
                convert()
                npu_int8 = arm('npu_int8', ref, backend)
        else:
            convert()
        cpu_int8 = arm('cpu_int8', ref)
        if a.xdna2:
            # Both traces were forced on the original BF16 continuation.
            report['npu_int8_vs_cpu_int8'] = [dict(id=row['id'], **parity(cz, nz))
                for (row, _), (_, cz), (_, nz) in zip(cases, cpu_int8, npu_int8)]
        report['status'] = 'completed_development_measurement'
    except BaseException as e:
        report['status'] = 'failed'; report['error_type'] = type(e).__name__; save(); raise
    finally:
        if backend: backend.close()
        report['process_end'] = process_sample(); report['gpu_end'] = gpu_sample(); save()
    print(json.dumps({k:v['summary'] for k,v in report['arms'].items()}, indent=2))


if __name__ == '__main__': main()
