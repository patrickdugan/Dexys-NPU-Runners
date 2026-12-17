"""Local, single-stream experimental OpenAI endpoint for Voltron. Greedy only."""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = Path(__file__).resolve().parent
MODEL = 'voltron-1.2-mini'
REV = '431f1a60399517f28948114cc4e4655f73cda537'
MAX_BODY = 65536


def check_receipt(r, fingerprint, roots, memory):
    """Fail closed on malformed or inadequate development evidence. Not attestation."""
    from matrix_bench import correct
    def require(ok, why):
        if not ok:
            raise ValueError(why)
    def metric(p, min_top1, max_kl):
        steps, hits, kl = p['steps'], p['top1_matches'], p['mean_kl']
        require(type(steps) is int and type(hits) is int and steps > 0 and 0 <= hits <= steps
                and math.isfinite(kl) and -1e-5 <= kl <= max_kl and hits/steps >= min_top1,
                'paired parity below threshold')
    try:
        require(r['schema'] == 'voltron-npu-02/matrix-v1' and r['revision'] == REV
                and r['verified_files'] == 22 and r['runtime_fingerprint'] == fingerprint,
                'model or source/runtime provenance mismatch')
        require(r['status'] == 'completed_development_measurement' and r['xdna2_requested'] is True
                and r['roots'] == 32 and r['tokens'] >= 32 and r['chunk'] > 0
                and r['scope'] == 'layers' and r['max_projections'] == 0,
                'need completed 32-root all-layer development receipt')
        metric(r['cpu_chunk_parity'], .99, .001)
        metric(r['cpu_uncached_prefix_parity'], .99, .001)
        names = r['projection_install']['names']
        require(isinstance(names, list) and len(names) > 1 and len(set(names)) == len(names),
                'projection inventory missing')
        target = 'npu_'+memory
        base = r['arms']['cpu_bf16']['rows']; cand = r['arms'][target]['rows']
        require(len(base) == len(cand) == len(roots) == 32, 'incomplete roster')
        solves = [0, 0]; steps = hits = 0; kls = []
        for root, b, c in zip(roots, base, cand):
            for i, row in enumerate((b,c)):
                require(row['id'] == root['id'] and row['prompt_sha256'] == root['prompt_sha256']
                        and row['gold'] == root['gold'], 'roster mismatch')
                ok = correct(row['response'], root['gold'])
                require(row['correct'] is ok, 'inconsistent verifier receipt')
                require(0 < len(row['greedy']['tokens']) <= r['tokens'], 'invalid token count')
                solves[i] += ok
            p = c['paired']; require(p['steps'] == len(b['greedy']['tokens']), 'unpaired continuation')
            require(type(p['top1_matches']) is int and 0 <= p['top1_matches'] <= p['steps']
                    and math.isfinite(p['mean_kl']) and p['mean_kl'] >= -1e-5, 'invalid parity metric')
            hits += p['top1_matches']; steps += p['steps']; kls.append(p['mean_kl'])
        require(solves[0] >= 16 and solves[1] >= solves[0]-2, 'insufficient verified task accuracy')
        require(hits/steps >= .90 and sum(kls)/len(kls) <= .05, 'aggregate parity below threshold')
        require(r['arms'][target]['native_dispatch_delta']['mm_calls'] > 0, 'missing native dispatch')
        if memory == 'int8':
            layers = r['memory_conversion']['layers']
            require(sorted(x['inject_layer'] for x in layers) == [2,6,10,14,18,22]
                    and all(x['saved_bytes'] > 0 and x['compared_addresses'] > 0
                            and math.isfinite(x['max_relative_rmse']) and 0 <= x['max_relative_rmse'] <= .02
                            for x in layers), 'missing successful INT8 lookup probes')
        return dict(names=names, chunk=r['chunk'], tokens=r['tokens'], baseline_solves=solves[0],
                    candidate_solves=solves[1], paired_top1=hits/steps, mean_kl=sum(kls)/len(kls))
    except (KeyError, TypeError, IndexError, ZeroDivisionError) as e:
        raise ValueError('malformed or incomplete readiness receipt') from e


def parse_request(obj, max_tokens):
    if not isinstance(obj, dict): raise ValueError('expected JSON object')
    allowed = {'model','messages','max_tokens','max_completion_tokens','temperature','top_p','n','stream'}
    if set(obj)-allowed: raise ValueError('unsupported request field')
    if obj.get('model', MODEL) != MODEL: raise ValueError('unknown model')
    if obj.get('temperature', 0) != 0 or obj.get('top_p', 1) != 1 or obj.get('n', 1) != 1 or obj.get('stream', False) is not False:
        raise ValueError('only greedy nonstreaming single completions are supported')
    if 'max_tokens' in obj and 'max_completion_tokens' in obj: raise ValueError('ambiguous token limit')
    limit = obj.get('max_tokens', obj.get('max_completion_tokens', max_tokens))
    if type(limit) is not int or not 1 <= limit <= max_tokens: raise ValueError('invalid completion token budget')
    messages = obj.get('messages')
    if not isinstance(messages, list) or not 1 <= len(messages) <= 64: raise ValueError('invalid messages')
    for m in messages:
        if (not isinstance(m, dict) or set(m) != {'role','content'} or m['role'] not in ('system','user','assistant')
                or not isinstance(m['content'], str)): raise ValueError('only text system/user/assistant messages supported')
    if messages[-1]['role'] != 'user': raise ValueError('last message must be user')
    return messages, limit


class Engine:
    def __init__(self, tokenizer, model, reset, context, chunk, backend=None):
        self.tokenizer, self.model, self.reset = tokenizer, model, reset
        self.context, self.chunk, self.backend = context, chunk, backend
        self.failed = False

    def complete(self, messages, limit):
        if self.failed: raise RuntimeError('engine failed; restart required')
        import torch
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer(prompt, return_tensors='pt', add_special_tokens=False)['input_ids']
        length = ids.shape[1]
        if length < 1 or length + limit > self.context: raise ValueError('context budget exceeded')
        e = self.model.generation_config.eos_token_id
        eos = tuple(e if isinstance(e,(list,tuple)) else [e]) if e is not None else ()
        past = None; tokens = []; finish = 'length'
        try:
            self.reset(self.model); before = self.backend.stats() if self.backend else None
            with torch.inference_mode():
                for start in range(0, length, self.chunk):
                    out = self.model(input_ids=ids[:,start:start+self.chunk], past_key_values=past, use_cache=True, logits_to_keep=1)
                    past = out.past_key_values
                    if past is None: raise RuntimeError('missing cache')
                for i in range(limit):
                    z = out.logits[0,-1]
                    if not torch.isfinite(z).all(): raise RuntimeError('nonfinite logits')
                    token = int(z.argmax()); tokens.append(token)
                    if token in eos: finish = 'stop'; break
                    if i+1 == limit: break
                    out = self.model(input_ids=torch.tensor([[token]], dtype=torch.long), past_key_values=past, use_cache=True, logits_to_keep=1)
                    past = out.past_key_values
                    if past is None: raise RuntimeError('missing cache')
            if self.backend and self.backend.stats()['mm_calls'] <= before['mm_calls']:
                raise RuntimeError('no native dispatch')
            return self.tokenizer.decode(tokens, skip_special_tokens=True), length, len(tokens), finish
        except BaseException:
            self.failed = True
            raise
        finally:
            try: self.reset(self.model)
            except BaseException:
                self.failed = True
                raise


def handler(engine, max_tokens, mode):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass  # no prompt logging
        def setup(self):
            super().setup(); self.connection.settimeout(15)
        def send_json(self, code, obj):
            data = json.dumps(obj, allow_nan=False).encode('utf-8')
            self.send_response(code); self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data))); self.send_header('Connection','close'); self.end_headers()
            self.wfile.write(data)
        def error_json(self, code, msg): self.send_json(code, {'error':{'message':msg,'type':'invalid_request_error' if code<500 else 'server_error'}})
        def do_GET(self):
            if self.path == '/v1/models': self.send_json(200, {'object':'list','data':[{'id':MODEL,'object':'model','owned_by':'local'}]})
            elif self.path == '/health': self.send_json(503 if engine.failed else 200, {'ready':not engine.failed,'mode':mode,'experimental':True})
            else: self.error_json(404,'unknown endpoint')
        def do_POST(self):
            if self.path != '/v1/chat/completions': self.error_json(404,'unknown endpoint'); return
            if engine.failed: self.error_json(503,'engine failed; restart required'); return
            try:
                if self.headers.get('Transfer-Encoding'): raise ValueError('transfer encoding unsupported')
                if self.headers.get_content_type() != 'application/json': raise ValueError('expected application/json')
                if self.headers.get('Origin'): raise ValueError('browser-origin requests unsupported')
                length = int(self.headers.get('Content-Length','0'))
                if not 0 < length <= MAX_BODY: raise ValueError('invalid body size')
                raw = self.rfile.read(length)
                if len(raw) != length: raise ValueError('incomplete body')
                messages, limit = parse_request(json.loads(raw), max_tokens)
                text, p, c, finish = engine.complete(messages, limit)
            except (ValueError, UnicodeError) as e: self.error_json(400,str(e)); return
            except Exception: self.error_json(503,'generation failed; inspect local runtime'); return
            self.send_json(200, {'id':'chatcmpl-'+uuid.uuid4().hex,'object':'chat.completion','created':int(time.time()),'model':MODEL,
                'choices':[{'index':0,'message':{'role':'assistant','content':text},'finish_reason':finish}],
                'usage':{'prompt_tokens':p,'completion_tokens':c,'total_tokens':p+c}})
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, required=True); p.add_argument('--trust-local-code', action='store_true', required=True)
    p.add_argument('--backend', choices=['cpu','xdna2'], default='cpu'); p.add_argument('--memory',choices=['bf16','int8'],default='bf16')
    p.add_argument('--receipt',type=Path); p.add_argument('--flm-dir',type=Path); p.add_argument('--bridge-dll',type=Path)
    p.add_argument('--port',type=int,default=18341); p.add_argument('--context',type=int,default=512); p.add_argument('--max-tokens',type=int,default=32)
    p.add_argument('--chunk',type=int,default=32); p.add_argument('--threads',type=int,default=2); a=p.parse_args()
    if not 1<=a.port<=65535 or not 1<=a.max_tokens<a.context<=4096 or min(a.chunk,a.threads)<1: p.error('invalid budgets')
    from runner import verify_snapshot, load_model, ProjectionBridge
    from matrix_bench import runtime_fingerprint, roster
    from memory_int8 import quantize_all
    import torch
    qualification = None
    if a.backend == 'xdna2':
        if not a.receipt: p.error('XDNA2 serving requires a full development receipt')
        qualification = check_receipt(json.loads(a.receipt.read_text(encoding='utf-8')), runtime_fingerprint(), roster(32), a.memory)
        if a.chunk != qualification['chunk'] or a.max_tokens > qualification['tokens']: p.error('serve settings exceed qualified chunk/token budget')
    verify_snapshot(a.model_dir,HERE/'snapshot.json'); torch.set_num_threads(a.threads)
    tokenizer, model, reset = load_model(a.model_dir)
    if a.memory == 'int8':
        from voltron_ngram import get_ngram_modules
        quantize_all(model,get_ngram_modules(model))
    native = bridge = None
    try:
        if a.backend == 'xdna2':
            sys.path.insert(0,str(HERE.parents[1]/'shared'/'xdna2-deli-engine'))
            from npu_deli.xdna2_backend import Xdna2DeliBackend
            kw = {'pmode':None}
            if a.flm_dir: kw['flm_dir']=a.flm_dir
            if a.bridge_dll: kw['bridge_dll']=a.bridge_dll
            native = Xdna2DeliBackend(**kw); bridge = ProjectionBridge(native); bridge.install(model,'layers')
            if bridge.names != qualification['names']: raise RuntimeError('projection inventory changed')
        eng = Engine(tokenizer,model,reset,a.context,a.chunk,native)
        eng.complete([{'role':'user','content':'Return only the integer 2.'}],1)
        with HTTPServer(('127.0.0.1',a.port),handler(eng,a.max_tokens,a.backend+'-'+a.memory)) as server:
            print(f'Experimental local endpoint: http://127.0.0.1:{a.port}/v1',flush=True)
            server.serve_forever()
    finally:
        if bridge: bridge.close()
        if native: native.close()


if __name__ == '__main__': main()
