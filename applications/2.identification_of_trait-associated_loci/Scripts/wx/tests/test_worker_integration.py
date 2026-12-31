import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "lib"))
from aggregation import uniform_causal_expectation  # noqa: E402
from chr6_worker import process_tile  # noqa: E402
from sequence_builder import SequenceRecord  # noqa: E402


class FakeBuilder:
    def __init__(self):
        self.samples = [SimpleNamespace(sample_id=f"s{i}", label=i // 2) for i in range(4)]
        self.labels = np.array([0, 0, 1, 1])
        self.sample_ids = np.array([f"s{i}" for i in range(4)])

    def build_window(self, start, end):
        # Sample 2 carries two insertion tokens at reference anchor 3.
        base = [1, 2, 3, 4, 5, 6]
        records = []
        for i in range(4):
            positions = base if i != 2 else [1, 2, 3, 3, 3, 4, 5, 6]
            records.append(SequenceRecord(f"s{i}", i // 2, "A" * len(positions), np.array(positions)))
        return records


class FakeExtractor:
    def score_same_length_sequences(self, sequences, horizon, include_self, block_rows, batch_size):
        output = []
        for sample, sequence in enumerate(sequences):
            expectation = uniform_causal_expectation(len(sequence), horizon, include_self, True)
            # Uniform-normalized values become sample+1. Insertion tokens therefore
            # collapse to the same per-sample mean rather than inflate the anchor.
            output.append((expectation * (sample + 1)).astype(np.float32))
        return output


class WorkerIntegrationTests(unittest.TestCase):
    def test_process_tile_uses_sample_counts_and_atomic_output(self):
        cfg = {
            "attention": {"horizon": 2, "include_self": True, "layer_index": -2,
                          "normalization": {"method": "test"}},
            "runtime": {"block_rows": 3, "batch_size": 1},
            "tiling": {"boundary_policy": "trim_incomplete_direction"},
        }
        tile = {"tile_id": "tile_test", "chrom": "6", "core_start": 0, "core_end": 6,
                "window_ids": ["w0"]}
        windows = {"w0": {"window_id": "w0", "start": 0, "end": 6}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_manifest.json").write_text(json.dumps({"fingerprint": "test"}))
            process_tile(tile, windows, FakeBuilder(), FakeExtractor(), cfg, root)
            out = root / "tiles/tile_test"
            self.assertTrue((out / ".done").exists())
            fwd = np.load(out / "fwd.npy")
            rev = np.load(out / "rev.npy")
            # Forward first four reference positions have a full two-row horizon.
            np.testing.assert_allclose(fwd[:, :2], [[1, 1], [2, 2], [3, 3], [4, 4]])
            # Sample 2 insertion anchor remains 3, not 9.
            self.assertAlmostEqual(float(fwd[2, 2]), 3.0, places=5)
            self.assertTrue(np.isnan(fwd[:, -1]).all())
            self.assertTrue(np.isnan(rev[:, 0]).all())
            metadata = json.loads((out / "metadata.json").read_text())
            self.assertEqual(metadata["shape"], [4, 6])
            self.assertTrue(metadata["stats_written"])


if __name__ == "__main__":
    unittest.main()
