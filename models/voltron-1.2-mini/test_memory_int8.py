import gc
import unittest
import weakref
from types import SimpleNamespace

import torch
from torch import nn
from memory_int8 import RowInt8Table, install_int8, native_cases, quantize_all


class ToyEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(256, 64, dtype=torch.bfloat16)
        self.context_len, self.eos_token_id, self.pad_token_id = 3, 99, 98
        with torch.no_grad():
            self.table.weight[0].zero_()
            self.table.weight[1] *= 1e-12

    def forward(self, ids, tok_hist=None):
        full = ids if tok_hist is None else torch.cat([tok_hist, ids], 1)
        padded = torch.nn.functional.pad(full, (1, 0), value=self.eos_token_id)
        prev, cur = padded[:, :-1], padded[:, 1:]
        prev = torch.where((prev==self.eos_token_id)|(prev==self.pad_token_id), 0, prev)
        h = ((prev*13)^cur) % 256
        h = h[:, -ids.shape[1]:]
        x = self.table(h.to(self.table.weight.device)).to(self.table.weight.dtype)
        return x, full[:, -self.context_len:]


class Divergent(ToyEmbed):
    def forward(self, ids, tok_hist=None):
        if isinstance(self.table, RowInt8Table):
            ids = ids + 1
        return super().forward(ids, tok_hist)


class DirectWeight(ToyEmbed):
    def forward(self, ids, tok_hist=None):
        return self.table.weight[ids], ids


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        torch.set_num_threads(1)

    def test_row_error_tiny_zero_and_storage(self):
        e = ToyEmbed().table
        q = RowInt8Table(e, 17)
        ids = torch.arange(256)
        a, b = e(ids).float(), q(ids).float()
        self.assertTrue(torch.isfinite(b).all())
        self.assertEqual(b[0].count_nonzero().item(), 0)
        self.assertGreater(b[1].abs().max().item(), 0)
        # Allow BF16 output rounding in addition to integer rounding.
        tol = q.scale*.51 + a.abs()*.008 + 1e-30
        self.assertTrue(((a-b).abs() <= tol).all())
        self.assertEqual(q.storage_bytes, 256*(64+4))
        self.assertLess(q.storage_bytes, e.weight.numel()*e.weight.element_size())
        with self.assertRaises(IndexError): q(torch.tensor([-1]))
        with self.assertRaises(IndexError): q(torch.tensor([256]))
        with self.assertRaises(ValueError): q(torch.tensor([1.]))

    def test_native_hash_history_and_release(self):
        e = ToyEmbed()
        ref = weakref.ref(e.table.weight)
        cases = native_cases(e, 100)
        receipt = install_int8(e, cases, 19)
        gc.collect()
        self.assertIsNone(ref())
        self.assertTrue(receipt['original_parameter_released'])
        self.assertGreater(receipt['compared_addresses'], 0)
        self.assertEqual(receipt['probe_count'], 5)
        self.assertLess(receipt['max_relative_rmse'], .02)
        seq = cases[2][0]
        a, _ = e(seq)
        first, hist = e(seq[:, :9])
        rest, _ = e(seq[:, 9:], tok_hist=hist)
        torch.testing.assert_close(a, torch.cat([first, rest], 1), rtol=0, atol=0)

    def test_mismatch_rolls_back(self):
        e = Divergent(); old = e.table
        with self.assertRaisesRegex(RuntimeError, 'parity failed'):
            install_int8(e, native_cases(e, 100))
        self.assertIs(e.table, old)

    def test_direct_weight_unsupported(self):
        e = DirectWeight(); old = e.table
        with self.assertRaisesRegex(RuntimeError, 'unsupported'):
            install_int8(e, native_cases(e, 100))
        self.assertIs(e.table, old)

    def test_nonfinite_and_multilayer(self):
        e = ToyEmbed()
        with torch.no_grad(): e.table.weight[5, 0] = float('nan')
        with self.assertRaises(ValueError): RowInt8Table(e.table)
        ples = [SimpleNamespace(embed=ToyEmbed(), inject_layer=i) for i in (2,6,10,14,18,22)]
        model = SimpleNamespace(config=SimpleNamespace(vocab_size=100))
        r = quantize_all(model, ples, 23)
        self.assertEqual(len(r['layers']), 6)
        self.assertEqual(r['saved_bytes'], 6*256*(64-4))
        self.assertTrue(all(x['original_parameter_released'] for x in r['layers']))


if __name__ == '__main__': unittest.main(verbosity=2)
