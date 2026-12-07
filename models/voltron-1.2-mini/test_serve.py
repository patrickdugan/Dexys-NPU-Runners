import copy
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer
from types import SimpleNamespace

import torch
from matrix_bench import roster
from serve import Engine, MODEL, REV, check_receipt, handler, parse_request


ROOTS = roster(32)
FP = {'files': {'runner.py': 'fixture'}, 'torch': 'fixture', 'transformers': 'fixture'}
MSG = [{'role':'user','content':'Return 2.'}]


def fixture():
    metric = {'steps':1, 'top1_matches':1, 'mean_kl':0.}
    rows = [dict(id=r['id'],prompt_sha256=r['prompt_sha256'],gold=r['gold'],
                 response=str(r['gold']),correct=True,greedy={'tokens':[1]},paired=dict(metric)) for r in ROOTS]
    return dict(schema='voltron-npu-02/matrix-v1',revision=REV,verified_files=22,runtime_fingerprint=FP,
                status='completed_development_measurement',xdna2_requested=True,roots=32,tokens=32,chunk=32,
                scope='layers',max_projections=0,cpu_chunk_parity=dict(metric),cpu_uncached_prefix_parity=dict(metric),
                projection_install={'names':['layer.0','layer.1']},
                arms={'cpu_bf16':{'rows':copy.deepcopy(rows)}, 'npu_bf16':{'rows':copy.deepcopy(rows),'native_dispatch_delta':{'mm_calls':32}},
                      'npu_int8':{'rows':copy.deepcopy(rows),'native_dispatch_delta':{'mm_calls':32}}},
                memory_conversion={'layers':[dict(inject_layer=i,saved_bytes=10,compared_addresses=5,max_relative_rmse=.003) for i in (2,6,10,14,18,22)]})


class Tokenizer:
    def apply_chat_template(self,*args,**kwargs): return 'prompt'
    def __call__(self,*args,**kwargs): return {'input_ids':torch.tensor([[1,2,3]])}
    def decode(self,tokens,**kwargs): return ','.join(str(t) for t in tokens if t != 4)


class Model:
    generation_config=SimpleNamespace(eos_token_id=4)
    def __init__(self): self.calls=[];self.bad=False;self.dispatches=0
    def __call__(self, input_ids, past_key_values, **kwargs):
        prev=[] if past_key_values is None else past_key_values
        current=prev+input_ids.flatten().tolist();self.calls.append(current)
        self.dispatches+=1
        token=4 if len(current)>=4 else 2
        logits=torch.nn.functional.one_hot(torch.tensor([[token]]),5).float()
        if self.bad: logits[0,0,0]=float('nan')
        return SimpleNamespace(logits=logits,past_key_values=current)
    def stats(self): return {'mm_calls':self.dispatches}


class Tests(unittest.TestCase):
    def test_gate_pass(self):
        for memory in ('bf16','int8'):
            q=check_receipt(fixture(),FP,ROOTS,memory)
            self.assertEqual(q['candidate_solves'],32);self.assertEqual(q['paired_top1'],1.)

    def test_gate_mutations(self):
        mutations=[lambda r:r.update(runtime_fingerprint={}),lambda r:r.update(roots=4),
                   lambda r:r.update(max_projections=1),lambda r:r.update(status='failed'),
                   lambda r:r['cpu_uncached_prefix_parity'].update(mean_kl=.2),
                   lambda r:r['arms']['npu_int8']['native_dispatch_delta'].update(mm_calls=0),
                   lambda r:r['arms']['npu_int8']['rows'][0].update(prompt_sha256='wrong'),
                   lambda r:r['arms']['npu_int8']['rows'][0].update(correct=False),
                   lambda r:r['arms']['npu_int8']['rows'][0]['paired'].update(mean_kl=float('nan')),
                   lambda r:r['memory_conversion']['layers'].pop(),lambda r:r['arms'].pop('npu_int8')]
        for i,mutate in enumerate(mutations):
            with self.subTest(i=i):
                r=fixture();mutate(r)
                with self.assertRaises(ValueError):check_receipt(r,FP,ROOTS,'int8')

    def test_gate_nonvacuous_accuracy(self):
        r=fixture()
        for row in r['arms']['cpu_bf16']['rows']: row.update(correct=False,response='bad')
        with self.assertRaisesRegex(ValueError,'accuracy'):check_receipt(r,FP,ROOTS,'bf16')

    def test_parser(self):
        self.assertEqual(parse_request(dict(model=MODEL,messages=MSG,max_tokens=3),8),(MSG,3))
        for obj in [[],{'messages':MSG,'stream':True},{'messages':MSG,'temperature':.7},{'messages':MSG,'max_tokens':True},
                    {'messages':MSG,'max_tokens':9},{'messages':MSG,'tools':[]},{'messages':[{'role':'tool','content':'x'}]},
                    {'messages':MSG,'max_tokens':1,'max_completion_tokens':1}]:
            with self.subTest(obj=obj),self.assertRaises(ValueError):parse_request(obj,8)

    def test_engine_cache_and_reset(self):
        m=Model();resets=[];eng=Engine(Tokenizer(),m,lambda _:resets.append(1),8,2,m)
        self.assertEqual(eng.complete(MSG,4),('2',3,2,'stop'))
        self.assertEqual(m.calls,[[1,2],[1,2,3],[1,2,3,2]])
        self.assertEqual(eng.complete(MSG,1),('2',3,1,'length'))
        self.assertEqual(len(resets),4)
        with self.assertRaises(ValueError):eng.complete(MSG,6)
        self.assertFalse(eng.failed)

    def test_fail_closed(self):
        m=Model();m.bad=True;eng=Engine(Tokenizer(),m,lambda _:None,8,2,m)
        with self.assertRaises(RuntimeError):eng.complete(MSG,4)
        self.assertTrue(eng.failed)
        with self.assertRaisesRegex(RuntimeError,'restart'):eng.complete(MSG,4)
        m=Model();eng=Engine(Tokenizer(),m,lambda _:None,8,2,SimpleNamespace(stats=lambda:{'mm_calls':0}))
        with self.assertRaisesRegex(RuntimeError,'dispatch'):eng.complete(MSG,1)
        self.assertTrue(eng.failed)

    def test_http(self):
        m=Model();eng=Engine(Tokenizer(),m,lambda _:None,8,2)
        with HTTPServer(('127.0.0.1',0),handler(eng,4,'fixture')) as server:
            t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
            url='http://127.0.0.1:'+str(server.server_port)
            def call(path,body=None,headers=None):
                req=urllib.request.Request(url+path,data=None if body is None else json.dumps(body).encode(),headers=headers or {})
                try:
                    with urllib.request.urlopen(req,timeout=3) as f:return f.status,json.load(f)
                except urllib.error.HTTPError as f:return f.code,json.load(f)
            try:
                self.assertEqual(call('/health')[0],200)
                self.assertEqual(call('/v1/models')[1]['data'][0]['id'],MODEL)
                h={'Content-Type':'application/json'}
                status,r=call('/v1/chat/completions',{'messages':MSG,'max_tokens':4},h)
                self.assertEqual(status,200);self.assertEqual(r['usage']['total_tokens'],5);self.assertEqual(r['choices'][0]['finish_reason'],'stop')
                self.assertEqual(call('/v1/chat/completions',{'messages':MSG,'stream':True},h)[0],400)
                self.assertEqual(call('/v1/chat/completions',{'messages':MSG},dict(h,Origin='https://example.org'))[0],400)
                self.assertEqual(call('/v1/chat/completions',{'messages':MSG})[0],400)
                m.bad=True;self.assertEqual(call('/v1/chat/completions',{'messages':MSG},h)[0],503)
                self.assertEqual(call('/health')[0],503)
            finally: server.shutdown();t.join(3)


if __name__=='__main__':unittest.main(verbosity=2)
