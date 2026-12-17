"""CPU contract tests; fake RTM2 tests shape/dispatch plumbing, not NPU numerics."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from runner import ProjectionBridge, REV, parity, trace, verify_snapshot


class FakeBO:
    def __init__(self, owner):
        self.owner, self.closed = owner, False
        owner.live += 1
    def copy_from(self, packed):
        self.w = self.owner.last_weight
    def close(self):
        if not self.closed:
            self.closed = True
            self.owner.live -= 1


class FakeRTM2:
    has_rtm2 = True
    def __init__(self):
        self.live, self.calls = 0, 0
        self.fail = False
    def pack_q4k_from_fp32(self, w, n, k):
        self.last_weight = F.pad(w, (0, 0, 0, n-w.shape[0])).to(torch.bfloat16)
        return np.zeros((n//32)*(k//256)*4736, dtype=np.uint8)
    def alloc_u8(self, size):
        return FakeBO(self)
    def linear_multi_rtm2(self, a, projections, k):
        if self.fail:
            raise RuntimeError('simulated NPU dispatch failure')
        self.calls += 1
        return [F.linear(a, bo.w) for bo, n, act in projections]


class ToyModel:
    def __init__(self):
        self.reset_count = 0
    def reset(self, _):
        self.reset_count += 1
    def __call__(self, input_ids, past_key_values=None, **kwargs):
        prior = torch.empty(1, 0, dtype=torch.long) if past_key_values is None else past_key_values
        cache = torch.cat([prior, input_ids], dim=1)
        token = int(cache.sum() % 13)
        return SimpleNamespace(logits=F.one_hot(torch.tensor([[token]]), 13).float()*8,
                               past_key_values=cache)


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        torch.set_num_threads(1)

    def test_projection_chunks_bias_shape_restore(self):
        backend = FakeRTM2()
        lin = nn.Linear(256, 1051, dtype=torch.bfloat16).eval()
        x = torch.randn(2, 3, 256, dtype=torch.bfloat16)
        expected = lin(x)
        with ProjectionBridge(backend, 512) as bridge:
            self.assertTrue(bridge.attach('test', lin))
            # Real NPU returns BF16 before adding host bias. Test a tolerance for this rounding.
            torch.testing.assert_close(lin(x), expected, rtol=.03, atol=.025)
            self.assertEqual(bridge.calls, 3)
            self.assertEqual(lin(x[:, :0]).shape, (2, 0, 1051))
            self.assertEqual(backend.live, 3)
        self.assertEqual(backend.live, 0)
        self.assertNotIn('forward', lin.__dict__)
        self.assertTrue(torch.equal(lin(x), expected))

    def test_unsupported_and_failure(self):
        backend = FakeRTM2()
        lin = nn.Linear(256, 512).eval()
        with self.assertRaisesRegex(RuntimeError, 'simulated'):
            with ProjectionBridge(backend) as bridge:
                self.assertFalse(bridge.attach('unsupported', nn.Linear(255, 512)))
                self.assertTrue(bridge.attach('ok', lin))
                self.assertFalse(bridge.attach('duplicate', lin))
                backend.fail = True
                lin(torch.ones(1, 256))
        self.assertEqual(backend.live, 0)
        self.assertNotIn('forward', lin.__dict__)

    def test_reject_unavailable_or_bad_geometry(self):
        b = FakeRTM2()
        with self.assertRaises(ValueError):
            ProjectionBridge(b, 17)
        b.has_rtm2 = False
        with self.assertRaises(RuntimeError):
            ProjectionBridge(b)

    def test_chunk_and_teacher_forced_trace(self):
        m = ToyModel()
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        a, ref = trace(m, m.reset, ids, 5, 2)
        b, z = trace(m, m.reset, ids, 5, 5, forced=a['tokens'])
        self.assertEqual(a['tokens'], b['tokens'])
        self.assertEqual(parity(ref, z)['top1_matches'], 5)
        self.assertEqual(parity(ref, z)['mean_kl'], 0.)
        self.assertEqual(m.reset_count, 2)
        c, _ = trace(m, m.reset, ids, 5, 3, eos=(2,))
        self.assertEqual(len(c['tokens']), 1)

    def test_snapshot_tamper_and_extra_code(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'model'
            root.mkdir()
            f = root/'config.json'
            f.write_bytes(b'{}')
            manifest = Path(d)/'snapshot.json'
            manifest.write_text(json.dumps({'repo':'Akahsizrr/voltron-1.2-mini','revision':REV,
                'files':{'config.json':{'bytes':2,'sha256':hashlib.sha256(b'{}').hexdigest()}}}))
            self.assertEqual(verify_snapshot(root, manifest), 1)
            f.write_bytes(b'[]')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                verify_snapshot(root, manifest)
            f.write_bytes(b'{}')
            (root/'extra.py').write_text('print(1)')
            with self.assertRaisesRegex(ValueError, 'unlisted Python'):
                verify_snapshot(root, manifest)


if __name__ == '__main__':
    unittest.main(verbosity=2)
