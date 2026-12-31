import sys
import unittest
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parents[1] / "lib"
sys.path.insert(0, str(LIB))
from aggregation import (  # noqa: E402
    accumulate_sample_window,
    collapse_coordinate_means,
    normalize_token_scores,
    uniform_causal_expectation,
)


class AggregationTests(unittest.TestCase):
    def test_uniform_expectation_inclusive_self(self):
        got = uniform_causal_expectation(5, 2, include_self=True)
        expected = np.array([1 + 1 / 2 + 1 / 3, 1 / 2 + 1 / 3 + 1 / 4, 1 / 3 + 1 / 4 + 1 / 5, np.nan, np.nan])
        np.testing.assert_allclose(got[:3], expected[:3])
        self.assertTrue(np.isnan(got[3:]).all())

    def test_uniform_scores_normalize_to_one(self):
        expectation = uniform_causal_expectation(8, 3, True)
        normalized = normalize_token_scores(expectation, 3, True)
        np.testing.assert_allclose(normalized[:5], 1.0)
        self.assertTrue(np.isnan(normalized[5:]).all())

    def test_insertion_tokens_collapse_by_mean(self):
        positions = np.array([10, 11, 11, 11, 12])
        scores = np.array([1.0, 2.0, 4.0, 6.0, 9.0])
        indices, values = collapse_coordinate_means(positions, scores, core_start=9, core_end=12)
        np.testing.assert_array_equal(indices, [0, 1, 2])
        np.testing.assert_allclose(values, [1.0, 4.0, 9.0])

    def test_counts_are_per_sample_not_shared(self):
        sums = np.zeros((2, 3), dtype=np.float32)
        counts = np.zeros((2, 3), dtype=np.uint16)
        accumulate_sample_window(sums[0], counts[0], np.array([1]), np.array([2.0]))
        accumulate_sample_window(sums[1], counts[1], np.array([1]), np.array([7.0]))
        accumulate_sample_window(sums[1], counts[1], np.array([1]), np.array([9.0]))
        np.testing.assert_array_equal(counts[:, 1], [1, 2])
        np.testing.assert_allclose(sums[:, 1], [2.0, 16.0])


if __name__ == "__main__":
    unittest.main()
