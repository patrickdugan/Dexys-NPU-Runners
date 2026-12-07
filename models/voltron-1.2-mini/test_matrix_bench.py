import unittest
from types import SimpleNamespace
import torch
from matrix_bench import roster, correct, run_arm, prefix_reference


class Tokenizer:
    def decode(self, tokens, skip_special_tokens=True): return str(tokens[-1])


def fake_trace(model, reset, ids, steps, chunk, forced=None, eos=()):
    reset(model)
    model.inputs.append((ids.clone(), None if forced is None else list(forced), steps))
    tokens = [int(ids.sum()) % 7]*steps
    z = torch.nn.functional.one_hot(torch.tensor(tokens), 7).float()
    return dict(tokens=tokens, prefill_tps=10., decode_tps=2.), z


def fake_parity(a,b):
    return dict(mean_kl=0., top1_matches=int((a.argmax(-1)==b.argmax(-1)).sum()),steps=len(a))


class Backend:
    def stats(self): return {'mm_calls':0}


class Tests(unittest.TestCase):
    def test_roster_stable_and_strict(self):
        rows = roster(32)
        self.assertEqual(rows, roster(32))
        self.assertEqual(len({r['prompt_sha256'] for r in rows}),32)
        self.assertEqual(len({r['domain'] for r in rows}),4)
        self.assertTrue(correct(' 17\n',17)); self.assertFalse(correct('answer: 17',17))
        with self.assertRaises(ValueError): roster(33)

    def test_matched_prefix_and_greedy(self):
        model = SimpleNamespace(inputs=[])
        reset = lambda _: None
        cases = [(r,torch.tensor([[i+1]])) for i,r in enumerate(roster(4))]
        args = (model,reset,Tokenizer(),cases,3,2,(),fake_trace,fake_parity)
        base, ref = run_arm(*args)
        result, _ = run_arm(*args, reference=ref)
        self.assertEqual(base['summary']['roots'],4)
        self.assertEqual(result['summary']['paired_top1'],1.)
        self.assertEqual(result['summary']['greedy_exact'],4)
        self.assertEqual(result['summary']['capped'],4)
        self.assertEqual(len(model.inputs),12)
        for i in range(4):
            self.assertEqual(model.inputs[4+2*i][1],ref[i][0]['tokens'])
            self.assertIsNone(model.inputs[5+2*i][1])
        with self.assertRaisesRegex(RuntimeError,'no native'):
            run_arm(*args,reference=ref,backend=Backend())

    def test_independent_uncached_prefixes(self):
        calls = []
        def model(**kw):
            self.assertFalse(kw['use_cache'])
            calls.append(kw['input_ids'].tolist())
            return SimpleNamespace(logits=torch.ones(1,1,5)*len(calls))
        resets = []
        z = prefix_reference(model, lambda _: resets.append(1), torch.tensor([[1,2]]), [3,4,5],3)
        self.assertEqual(calls, [[[1,2]],[[1,2,3]],[[1,2,3,4]]])
        self.assertEqual(len(resets),3); self.assertEqual(z.shape,(3,5))


if __name__ == '__main__': unittest.main(verbosity=2)
