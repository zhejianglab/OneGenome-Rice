"""CPU/NumPy-only diagnostics tests: no model, torch, pysam or cyvcf2 required."""
import gzip
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

WX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WX))
from representation_diagnostics import (  # noqa: E402
    LAYERS, PooledLayerExtractor, diagnostic_windows, model_dtype,
    paired_embeddings, representation_metrics, reverse_complement,
)


class PairingTests(unittest.TestCase):
    @staticmethod
    def encode(sequences):
        # Direction-sensitive, unique values ensure mispairing cannot cancel.
        codes = {base: index for index, base in enumerate("ACGTN", 1)}
        matrix = np.asarray([[sum((i + 1) * codes[base] for i, base in enumerate(sequence)),
                              len(sequence), codes[sequence[0]]] for sequence in sequences], dtype=np.float32)
        return {layer: matrix + 10 * layer for layer in LAYERS}

    def test_forward_reverse_pairing_across_multiple_batches_and_tail(self):
        sequences = ["AAAA", "ACGTA", "GGC", "CATN", "TACGAA"]
        expected = {layer: 0.5 * self.encode(sequences)[layer] +
                           0.5 * self.encode([reverse_complement(s) for s in sequences])[layer]
                    for layer in LAYERS}
        for batch_size in (1, 2, 3, 4, 5, 8):
            with self.subTest(batch_size=batch_size):
                calls = []

                def embed(batch):
                    calls.append(list(batch))
                    return self.encode(batch)

                got = paired_embeddings(sequences, embed, batch_size)
                for layer in LAYERS:
                    np.testing.assert_array_equal(got[layer], expected[layer])
                self.assertTrue(all(len(batch) <= batch_size for batch in calls))
                for offset in range(0, len(calls), 2):
                    self.assertEqual(calls[offset + 1], [reverse_complement(s) for s in calls[offset]])
                if batch_size == 2:
                    self.assertEqual([len(batch) for batch in calls], [2, 2, 2, 2, 1, 1])

    def test_identical_reference_inputs_remain_invariant(self):
        got = paired_embeddings(["ACGTAAC"] * 7, self.encode, batch_size=3)
        for embedding in got.values():
            np.testing.assert_array_equal(embedding, np.repeat(embedding[:1], 7, axis=0))
            metrics = representation_metrics(embedding)
            self.assertEqual(metrics["total_variance"], 0)
            self.assertTrue(np.isnan(metrics["top1_variance_ratio"]))
            self.assertTrue(np.isnan(metrics["participation_ratio"]))

    def test_bad_batches_and_shapes_are_rejected(self):
        for sequences, batch_size in (([], 2), (["AC"], 0), (["AC"], -1)):
            with self.assertRaises(ValueError):
                paired_embeddings(sequences, self.encode, batch_size)
        with self.assertRaises(ValueError):
            paired_embeddings(["AC", "GT"], lambda batch: {-1: np.zeros((1, 3))}, 2)


class MetricTests(unittest.TestCase):
    def test_known_unequal_spectrum_and_translation(self):
        values = np.asarray([[2, 0], [-2, 0], [0, 1], [0, -1]], dtype=float)
        for shifted in (values, values + [13, -27]):
            metrics = representation_metrics(shifted)
            self.assertAlmostEqual(metrics["total_variance"], 10 / 3)
            self.assertAlmostEqual(metrics["top1_variance_ratio"], 4 / 5)
            self.assertAlmostEqual(metrics["participation_ratio"], 25 / 17)

    def test_rank_one_and_equal_rank_two(self):
        rank_one = representation_metrics(np.asarray([[-2, -4], [0, 0], [2, 4]]))
        self.assertAlmostEqual(rank_one["top1_variance_ratio"], 1)
        self.assertAlmostEqual(rank_one["participation_ratio"], 1)
        rank_two = representation_metrics(np.asarray([[1, 0], [-1, 0], [0, 1], [0, -1]]))
        self.assertAlmostEqual(rank_two["top1_variance_ratio"], 0.5)
        self.assertAlmostEqual(rank_two["participation_ratio"], 2)

    def test_invariant_decimal_and_single_accession(self):
        for values in (np.full((200, 3), 0.1), np.zeros((3, 2)), np.asarray([[0.1, 0.3]])):
            metrics = representation_metrics(values)
            self.assertEqual(metrics["total_variance"], 0)
            self.assertTrue(np.isnan(metrics["top1_variance_ratio"]))
            self.assertTrue(np.isnan(metrics["participation_ratio"]))

    def test_invalid_matrix(self):
        for values in (np.zeros((0, 2)), np.zeros(3), np.asarray([[np.nan]]), np.asarray([[np.inf]])):
            with self.assertRaises(ValueError):
                representation_metrics(values)


class WindowTests(unittest.TestCase):
    # Actual MSU R7 gene feature coordinates, not hardcoded runtime centers.
    GFF = ("##gff-version 3\n"
           "Chr6\tMSU_osa1r7\tgene\t1765622\t1770656\t.\t+\t.\tID=LOC_Os06g04200\n"
           "Chr6\tMSU_osa1r7\tmRNA\t1765622\t1770656\t.\t+\t.\tID=LOC_Os06g04200.1\n"
           "Chr6\tMSU_osa1r7\tgene\t6748358\t6753338\t.\t+\t.\tID=LOC_Os06g12450\n")

    def test_actual_16_and_64_kb_spans_and_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".gff3", ".gff3.gz"):
                path = Path(directory) / ("annotation" + suffix)
                opener = gzip.open if suffix.endswith("gz") else open
                with opener(path, "wt") as handle:
                    handle.write(self.GFF)
                windows = diagnostic_windows(path, "6", 31247557)
                self.assertEqual(len(windows), 6)
                for name, midpoint in (("Wx", 1768139), ("ALK", 6750848)):
                    for extent in (8000, 32000):
                        row = next(w for w in windows if w["window_id"] == f"{name}_plusminus_{extent}bp")
                        self.assertEqual(row["gene_midpoint_1based"], midpoint)
                        self.assertEqual(row["start_bed"], midpoint - 1 - extent)
                        self.assertEqual(row["end_bed"], midpoint - 1 + extent)
                        self.assertEqual(row["one_sided_extent_bp"], extent)
                        self.assertEqual(row["total_reference_span_bp"], 2 * extent)
                        self.assertEqual(row["end_bed"] - row["start_bed"], 2 * extent)
                self.assertEqual([(w["start_bed"], w["end_bed"]) for w in windows if not w["gene_id"]],
                                 [(3000000, 3040000), (4500000, 4540000)])

    def test_missing_annotation_and_clipping_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotation.gff3"
            path.write_text(self.GFF)
            with self.assertRaises(ValueError):
                diagnostic_windows(path, "6", 2000000)
            path.write_text(self.GFF.splitlines()[1] + "\n")
            with self.assertRaises(ValueError):
                diagnostic_windows(path, "6", 31247557)


class DependencyAndLayerTests(unittest.TestCase):
    def test_import_and_cli_help_without_heavy_dependencies(self):
        code = """
import importlib.abc, runpy, sys
class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'pysam', 'cyvcf2'}:
            raise AssertionError('unexpected heavy dependency: ' + fullname)
sys.meta_path.insert(0, BlockHeavy())
sys.argv = [sys.argv[1], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        result = subprocess.run([sys.executable, "-c", code, str(WX / "representation_diagnostics.py")],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--batch-size", result.stdout)

    def test_dtype_aliases(self):
        fake_torch = SimpleNamespace(bfloat16=object(), float16=object(), float32=object())
        for short, long in (("bf16", "bfloat16"), ("fp16", "float16"), ("fp32", "float32")):
            self.assertIs(model_dtype(short, fake_torch), getattr(fake_torch, long))
            self.assertIs(model_dtype(long, fake_torch), getattr(fake_torch, long))
        with self.assertRaises(ValueError):
            model_dtype("int8", fake_torch)

    def test_selected_block_hooks_and_one_base_one_token_assertion(self):
        registered, removed = [], []

        def block(index):
            def register(_hook):
                registered.append(index)
                return SimpleNamespace(remove=lambda: removed.append(index))
            return SimpleNamespace(register_forward_hook=register)

        model = SimpleNamespace(model=SimpleNamespace(layers=[block(i) for i in range(8)]))
        tokenizer = lambda sequences, **kwargs: {"input_ids": np.zeros((len(sequences), 2), dtype=int)}
        extractor = PooledLayerExtractor(model, tokenizer, "cpu")
        self.assertEqual(registered, [2, 5, 6, 7])
        # Reject a compressed/multi-base tokenizer before any model forward.
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            with self.assertRaisesRegex(AssertionError, "one base must equal one token"):
                extractor.embed_batch(["ACGT"])
        extractor.close()
        self.assertEqual(removed, registered)
        self.assertFalse(extractor._pooled)


if __name__ == "__main__":
    unittest.main()
