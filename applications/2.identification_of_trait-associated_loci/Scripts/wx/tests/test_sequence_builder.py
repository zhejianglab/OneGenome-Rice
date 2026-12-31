import sys
import unittest
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parents[1] / "lib"
sys.path.insert(0, str(LIB))
from sequence_builder import apply_variants_with_positions, reverse_complement  # noqa: E402


class SequenceBuilderTests(unittest.TestCase):
    def test_invariant_window_is_preserved(self):
        sequence, positions = apply_variants_with_positions("ACGT", 101, [])
        self.assertEqual(sequence, "ACGT")
        np.testing.assert_array_equal(positions, [101, 102, 103, 104])

    def test_insertion_maps_to_anchor(self):
        sequence, positions = apply_variants_with_positions("ACGT", 101, [(1, "INS", "C", "CTT")])
        self.assertEqual(sequence, "ACTTGT")
        np.testing.assert_array_equal(positions, [101, 102, 102, 102, 103, 104])

    def test_deletion_keeps_anchor_and_masks(self):
        sequence, positions = apply_variants_with_positions("AACCGG", 1, [(1, "DEL", "ACC", "A")])
        self.assertEqual(sequence, "AANNGG")
        np.testing.assert_array_equal(positions, [1, 2, 3, 4, 5, 6])

    def test_reverse_complement(self):
        self.assertEqual(reverse_complement("ACGTN"), "NACGT")


if __name__ == "__main__":
    unittest.main()
