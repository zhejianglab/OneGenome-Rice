import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import warnings
import numpy as np

import torch

LIB = Path(__file__).resolve().parents[1] / "lib"
sys.path.insert(0, str(LIB))
from attention_kernel import fixed_horizon_causal_column_sums, select_attention_layer, AttentionExtractor  # noqa: E402


def naive(q, k, horizon, include_self):
    batch, heads, length, dim = q.shape
    logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) / dim**0.5
    future = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
    probabilities = torch.softmax(logits.masked_fill(future, -float("inf")), dim=-1)
    output = torch.zeros(batch, length)
    for p in range(length):
        first = p if include_self else p + 1
        last = min(length - 1, p + horizon)
        if first <= last:
            output[:, p] = probabilities[:, :, first:last + 1, p].sum(dim=-1).mean(dim=1)
    return output


class AttentionKernelTests(unittest.TestCase):
    def test_full_softmax_then_inclusive_band(self):
        torch.manual_seed(4)
        q = torch.randn(2, 3, 7, 4)
        k = torch.randn(2, 3, 7, 4)
        got = fixed_horizon_causal_column_sums(q, k, 3, True, block_rows=2)
        torch.testing.assert_close(got, naive(q, k, 3, True), atol=2e-6, rtol=2e-6)

    def test_excluding_self(self):
        torch.manual_seed(8)
        q = torch.randn(1, 2, 6, 3)
        k = torch.randn(1, 2, 6, 3)
        got = fixed_horizon_causal_column_sums(q, k, 2, False, block_rows=3)
        torch.testing.assert_close(got, naive(q, k, 2, False), atol=2e-6, rtol=2e-6)

    def test_large_horizon_still_bounds_both_matmul_axes(self):
        torch.manual_seed(29)
        q = torch.randn(1, 2, 97, 4)
        k = torch.randn_like(q)
        original = torch.matmul
        shapes = []
        def bounded(a, b):
            shapes.append((a.shape[-2], b.shape[-1]))
            self.assertLessEqual(a.shape[-2], 8)
            self.assertLessEqual(b.shape[-1], 8)
            return original(a, b)
        with patch('attention_kernel.torch.matmul', side_effect=bounded):
            got = fixed_horizon_causal_column_sums(q, k, 80, True, block_rows=8)
        self.assertGreater(len(shapes), 10)
        torch.testing.assert_close(got, naive(q, k, 80, True), atol=3e-6, rtol=3e-6)

    def test_future_extreme_logits_are_masked_before_exp(self):
        q = torch.full((1, 1, 7, 2), 100.0)
        k = torch.full_like(q, 100.0)
        k[:, :, 0, :] = -100.0
        got = fixed_horizon_causal_column_sums(q, k, 2, True, block_rows=3)
        self.assertTrue(torch.isfinite(got).all())
        torch.testing.assert_close(got, naive(q, k, 2, True), atol=2e-6, rtol=2e-6)

    def test_batch_fallback_preserves_unique_sample_order(self):
        extractor = AttentionExtractor.__new__(AttentionExtractor)
        extractor.captured = {'q': object()}
        attempts = []
        def fake(sequences, horizon, include_self, block_rows):
            attempts.append(list(sequences))
            if len(sequences) > 1:
                raise torch.OutOfMemoryError('synthetic batch OOM')
            return [np.full(len(sequences[0]), ord(sequences[0][0]), dtype=np.float32)]
        extractor.score_batch = fake
        with warnings.catch_warnings(record=True) as seen, patch('attention_kernel.torch.cuda.is_available', return_value=False):
            got = extractor.score_same_length_sequences(['AA', 'CC', 'AA'], 1, True, 8, 2)
        self.assertTrue(seen)
        self.assertEqual(attempts, [['AA', 'CC'], ['AA'], ['CC']])
        np.testing.assert_allclose([x[0] for x in got], [65,67,65])
        self.assertEqual(extractor.captured, {})

    def test_negative_layer_selector(self):
        layers = [SimpleNamespace(self_attn=object()) for _ in range(4)]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        attention, normalized, count = select_attention_layer(model, -2)
        self.assertIs(attention, layers[2].self_attn)
        self.assertEqual((normalized, count), (2, 4))


if __name__ == "__main__":
    unittest.main()
