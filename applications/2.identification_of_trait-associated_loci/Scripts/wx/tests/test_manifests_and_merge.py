import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from generate_windows import make_tiles, make_windows, window_starts  # noqa: E402
from merge_stats import bh_finite  # noqa: E402


class ManifestAndMergeTests(unittest.TestCase):
    def test_terminal_window_is_anchored_without_duplicate(self):
        starts = window_starts(100, 32, 8)
        self.assertEqual(starts[-1], 68)
        self.assertEqual(len(starts), len(set(starts)))

    def test_directional_tile_windows_are_derived(self):
        windows = make_windows("6", 100, 32, 8)
        tiles = make_tiles("6", 100, 50, 16, windows)
        self.assertEqual([(t["core_start"], t["core_end"]) for t in tiles], [(0, 50), (50, 100)])
        self.assertTrue(all(t["window_ids"] for t in tiles))

    def test_bh_uses_only_finite_positions(self):
        p = np.array([0.01, np.nan, 0.04, 0.03, np.inf])
        q = bh_finite(p)
        np.testing.assert_allclose(q[[0, 2, 3]], [0.03, 0.04, 0.04])
        self.assertTrue(np.isnan(q[[1, 4]]).all())


if __name__ == "__main__":
    unittest.main()
