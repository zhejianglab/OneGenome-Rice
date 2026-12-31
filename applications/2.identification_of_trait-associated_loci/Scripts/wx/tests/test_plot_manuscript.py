"""CPU-only plotting regression tests; all data/annotations are tiny fixtures."""
import contextlib
import csv
import gzip
import io
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import plot_manuscript as plotting  # noqa: E402


class PlotManuscriptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stats = self.root / "merged.npz"
        self.config = self.root / "config.json"
        self.gff = self.root / "R7 annotation.gff3.gz"
        self.output = self.root / "figures"
        self.write_gff()
        self.config.write_text(json.dumps({
            "chromosome": {"name": "Chr6", "contig": "6", "analysis_length": 7_000_000},
            "data": {"annotation_gff": self.gff.name, "font": None},
        }), encoding="utf-8")
        self.write_stats([1, 2, 3])

    def write_stats(self, positions, **overrides):
        positions = np.asarray(positions)
        data = {"positions": positions}
        for j, direction in enumerate(plotting.DIRECTIONS):
            data[f"{direction}_mwu_p"] = np.linspace(0.01, 0.5, positions.size) / (j + 1)
            data[f"{direction}_cohen_d"] = np.linspace(-0.25, 0.75, positions.size) * (j + 1)
        data.update(overrides)
        np.savez_compressed(self.stats, **data)
        return data

    def write_gff(self, wx=(1765622, 1770656), alk=(6748358, 6753338)):
        lines = ["##gff-version 3",
                 "##annotation-source MSU Rice Genome Annotation Project osa1r7",
                 f"Chr6\tMSU_osa1r7\tgene\t{wx[0]}\t{wx[1]}\t.\t+\t.\t"
                 "ID=LOC_Os06g04200;Name=LOC_Os06g04200",
                 f"Chr6\tMSU_osa1r7\tmRNA\t{wx[0]}\t{wx[1]}\t.\t+\t.\t"
                 "ID=LOC_Os06g04200.1;Parent=LOC_Os06g04200",
                 f"Chr6\tMSU_osa1r7\tgene\t{alk[0]}\t{alk[1]}\t.\t+\t.\t"
                 "ID=LOC_Os06g12450;Name=LOC_Os06g12450",
                 f"Chr6\tMSU_osa1r7\tgene\t{wx[0]+500}\t{wx[1]+500}\t.\t-\t.\t"
                 "ID=LOC_Os06g04210;Name=LOC_Os06g04210",
                 "Chr5\tMSU_osa1r7\tgene\t100\t200\t.\t+\t.\tID=WRONG_CONTIG"]
        with gzip.open(self.gff, "wt", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")

    def cfg(self):
        return plotting.load_config(self.config)

    def generate(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return plotting.generate_figures(self.cfg(), self.stats, self.output, **kwargs)

    def assert_outputs_valid(self, paths):
        for path in paths:
            self.assertTrue(path.is_file(), str(path))
            contents = path.read_bytes()
            if path.suffix == ".png":
                self.assertTrue(contents.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(contents), 1000)
            elif path.suffix == ".pdf":
                self.assertTrue(contents.startswith(b"%PDF-"))
                self.assertGreater(len(contents), 1000)
        self.assertEqual(plotting.plt.get_fignums(), [])

    def test_agg_backend(self):
        self.assertEqual(plotting.mpl.get_backend().lower(), "agg")

    def test_raw_scores_zero_float32_and_invalid_values(self):
        values = np.array([0, 1, 0.01, np.nan, np.inf, -1, 1.1], dtype=np.float32)
        before = values.copy()
        scores = plotting.raw_p_scores(values)
        np.testing.assert_allclose(scores[:3], [300, 0, 2], atol=1e-6)
        self.assertTrue(np.isnan(scores[3:]).all())
        np.testing.assert_array_equal(values, before)
        self.assertEqual(plotting.raw_p_scores(np.array([1e-310]))[0], 300)

    def test_bin_max_uses_global_1_based_bins_and_maxima(self):
        positions = np.array([1, 4999, 5000, 5001, 10000, 20001])
        values = np.array([1., 9., 4., 2., 6., 8.])
        x, y = plotting.bin_max(positions, values, 1, 20001, 5000)
        np.testing.assert_allclose(x, np.array([2500.5, 7500.5, 22500.5]) / 1e6)
        np.testing.assert_array_equal(y, [9, 6, 8])
        x, y = plotting.bin_max(positions, values, 5000, 10000, 5000)
        np.testing.assert_array_equal(y, [4, 6])

    def test_bin_max_ignores_missing_scores_and_empty_intervals(self):
        positions = np.array([1, 2, 6])
        values = np.array([np.nan, np.inf, 7.])
        x, y = plotting.bin_max(positions, values, 1, 6, 5)
        np.testing.assert_allclose(x, [8 / 1e6])
        np.testing.assert_array_equal(y, [7])
        for start, end in [(1, 2), (50, 60)]:
            x, y = plotting.bin_max(positions, values, start, end, 5)
            self.assertEqual(x.size, 0)
            self.assertEqual(y.size, 0)
        with self.assertRaisesRegex(ValueError, "positive"):
            plotting.bin_max(positions, values, 1, 6, 0)

    def test_archive_members_extracted_once_and_closed(self):
        # Instrument the actual NPZ object, including membership accesses:
        # NpzFile.__contains__ can otherwise accidentally decompress a member.
        real_load = np.load
        counts = Counter()
        closed = []

        class TrackedArchive:
            def __init__(self, *args, **kwargs):
                self.archive = real_load(*args, **kwargs)
                self.files = self.archive.files

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.archive.close()
                closed.append(True)

            def __getitem__(self, key):
                counts[key] += 1
                return self.archive[key]

        self.write_stats([1765761, 1767006, 6749000], unused_huge_array=np.array([99]))
        with mock.patch.object(plotting.np, "load", side_effect=TrackedArchive) as load:
            self.assert_outputs_valid(self.generate())
        load.assert_called_once_with(self.stats, allow_pickle=False)
        self.assertEqual(counts, Counter({key: 1 for key in ("positions", *plotting.STATS_KEYS)}))
        self.assertEqual(closed, [True])

    def test_load_stats_validates_missing_members(self):
        np.savez_compressed(self.stats, positions=np.array([1]))
        with self.assertRaisesRegex(ValueError, "required arrays"):
            plotting.load_stats(self.stats)

    def test_load_stats_validates_shapes_and_coordinates(self):
        for positions in ([2, 1], [1, 1], [0, 1], [1.5, 2.5], [], [[1, 2]]):
            with self.subTest(positions=positions):
                self.write_stats(positions)
                with self.assertRaises(ValueError):
                    plotting.load_stats(self.stats)
        self.write_stats([1, 2], rev_mwu_p=np.array([0.1]))
        with self.assertRaisesRegex(ValueError, "rev_mwu_p.*shape"):
            plotting.load_stats(self.stats)
        self.write_stats([1, 2], fwd_mwu_p=np.array(["a", "b"]))
        with self.assertRaisesRegex(ValueError, "real numeric"):
            plotting.load_stats(self.stats)

    def test_region_bounds_are_40kb_and_use_r7_coordinates(self):
        genes = plotting.read_genes(self.gff, "6", 7_000_000)
        self.assertEqual(len(genes), 3)  # No mRNA duplicates or Chr5 genes.
        wx = next(gene for gene in genes if gene[1] == "Wx")
        self.assertEqual(wx[2:4], (1765622, 1770656))
        region = plotting.region_bounds({"start": wx[2], "end": wx[3]})
        self.assertEqual(region, (1748140, 1788139))
        self.assertEqual(region[1] - region[0] + 1, 40000)
        self.assertEqual(plotting.region_bounds({"start": 1, "end": 10}), (1, 40000))

    def test_gene_track_uses_annotated_intervals_and_strands(self):
        genes = [{"gene_id": "LOC_Os06g04200", "alias": "Wx", "start": 100,
                  "end": 200, "strand": "+"},
                 {"gene_id": "LOC_Os06g04210", "alias": "", "start": 150,
                  "end": 300, "strand": "-"},
                 {"gene_id": "outside", "alias": "", "start": 1000,
                  "end": 1200, "strand": "+"}]
        fig, ax = plotting.plt.subplots()
        try:
            plotting.draw_gene_track(ax, genes, 50, 500)
            np.testing.assert_allclose(ax.lines[0].get_xdata(), [100/1e6, 200/1e6])
            self.assertEqual(ax.lines[1].get_marker(), ">")
            self.assertEqual(ax.lines[3].get_marker(), "<")
            np.testing.assert_allclose(ax.lines[3].get_xdata(), [150/1e6])
            self.assertNotEqual(ax.lines[0].get_ydata()[0], ax.lines[2].get_ydata()[0])
            self.assertEqual([text.get_text() for text in ax.texts], ["Wx", "LOC_Os06g04210"])
        finally:
            plotting.plt.close(fig)

    def test_sparse_known_variant_rows_match_coordinates_not_offsets(self):
        original = self.write_stats([50, 1765761, 1767006, 6749000])
        positions, data = plotting.load_stats(self.stats)
        rows = plotting.known_variant_rows(positions, data)
        self.assertEqual(len(rows), 6)
        for row in rows:
            index = 1 if row["position_1based"] == 1765761 else 2
            direction = row["direction"]
            self.assertEqual(row["raw_mwu_p"], original[f"{direction}_mwu_p"][index])
            self.assertEqual(row["cohen_d"], original[f"{direction}_cohen_d"][index])
            self.assertEqual(row["abs_cohen_d"], abs(row["cohen_d"]))

    def test_missing_known_coordinates_on_either_side_and_between(self):
        for positions, expected in [([1, 10], []), ([8000000], []),
                                    ([1765762, 1767005], []),
                                    ([1765761], [1765761] * 3),
                                    ([1767006], [1767006] * 3)]:
            with self.subTest(positions=positions):
                self.write_stats(positions)
                pos, data = plotting.load_stats(self.stats)
                rows = plotting.known_variant_rows(pos, data)
                self.assertEqual([row["position_1based"] for row in rows], expected)

    def test_tiny_fixture_skips_regions_and_known_barplots(self):
        paths = self.generate()
        self.assertEqual({path.name for path in paths}, {
            "chr6_raw_mwu_landscape.png", "chr6_raw_mwu_landscape.pdf", "known_variants.tsv"})
        self.assert_outputs_valid(paths)
        with (self.output / "known_variants.tsv").open() as handle:
            self.assertEqual(list(csv.DictReader(handle, delimiter="\t")), [])

    def test_all_nan_stats_and_single_coordinate_render(self):
        self.write_stats([1], **{key: np.array([np.nan]) for key in plotting.STATS_KEYS})
        self.assert_outputs_valid(self.generate())

    def test_full_small_fixture_produces_figures_and_exact_tsv(self):
        self.write_stats([1, 1765760, 1765761, 1767006, 1767007, 6748358, 6753338])
        paths = self.generate(bin_size=2500)
        expected_stems = {"chr6_raw_mwu_landscape", "Wx_40kb_raw_mwu",
                          "ALK_40kb_raw_mwu", "known_variants"}
        self.assertEqual(len(paths), 9)
        self.assertEqual({path.stem for path in paths}, expected_stems)
        self.assert_outputs_valid(paths)
        with (self.output / "known_variants.tsv").open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        positions, data = plotting.load_stats(self.stats)
        expected_rows = plotting.known_variant_rows(positions, data)
        self.assertEqual(len(rows), 6)
        for actual, expected in zip(rows, expected_rows):
            self.assertEqual(actual["direction"], expected["direction"])
            for field in ("raw_mwu_p", "cohen_d", "abs_cohen_d"):
                self.assertEqual(float(actual[field]), expected[field])

    def test_region_centres_come_from_configured_annotation_not_constants(self):
        self.write_gff(wx=(100000, 105000), alk=(200000, 205000))
        self.write_stats([100001, 200001])
        paths = self.generate()
        self.assertEqual(len(paths), 7)
        self.assertTrue((self.output / "Wx_40kb_raw_mwu.png").is_file())
        self.assertTrue((self.output / "ALK_40kb_raw_mwu.pdf").is_file())
        self.assertFalse((self.output / "known_variants.png").exists())

    def test_known_variant_bar_heights_use_raw_p_and_abs_effect(self):
        self.write_stats([1767006], fwd_mwu_p=np.array([0.001]),
                         rev_mwu_p=np.array([0.01]), sum_mwu_p=np.array([0.1]),
                         fwd_cohen_d=np.array([-0.5]), rev_cohen_d=np.array([-1.]),
                         sum_cohen_d=np.array([2.]))
        positions, data = plotting.load_stats(self.stats)
        with mock.patch.object(plotting, "save_figure", return_value=[]) as save:
            plotting.plot_known_variants(positions, data, self.root / "one_variant")
        fig = save.call_args.args[0]
        try:
            np.testing.assert_allclose([bar.get_height() for bar in fig.axes[0].patches], [3, 2, 1])
            np.testing.assert_allclose([bar.get_height() for bar in fig.axes[1].patches], [0.5, 1, 2])
        finally:
            plotting.plt.close(fig)

    def test_landscape_display_bin_size_is_not_hardcoded(self):
        positions, data = plotting.load_stats(self.stats)
        with mock.patch.object(plotting, "save_figure", return_value=[]) as save:
            plotting.plot_landscape(positions, data, [], self.root / "landscape", bin_size=2)
        fig = save.call_args.args[0]
        try:
            ax = fig.axes[0]
            self.assertIn("2-bp bin max", ax.get_ylabel())
            self.assertEqual([line.get_label() for line in ax.lines], ["F", "RC"])
            expected = plotting.bin_max(positions, plotting.raw_p_scores(data["fwd_mwu_p"]), 1, 3, 2)
            np.testing.assert_allclose(ax.lines[0].get_ydata(), expected[1])
            self.assertEqual(ax.get_xlim(), (0, 4/1e6))
        finally:
            plotting.plt.close(fig)

    def test_repeated_generation_is_byte_deterministic_with_optional_font(self):
        self.generate()
        before = {path.name: path.read_bytes() for path in self.output.iterdir()}
        font = plotting.font_manager.findfont("DejaVu Sans")
        self.generate(font=font)
        after = {path.name: path.read_bytes() for path in self.output.iterdir()}
        self.assertEqual(before, after)

    def test_cli_parent_contract_default_bin_and_relative_gff(self):
        result = subprocess.run([sys.executable, str(SCRIPTS / "plot_manuscript.py"),
                                 "--config", str(self.config), "--stats", str(self.stats),
                                 "--output-dir", str(self.output)],
                                cwd=self.root, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Skipping known-variant", result.stdout)
        self.assert_outputs_valid(list(self.output.iterdir()))

    def test_nonpositive_bin_size_rejected_before_reading_data(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            self.generate(bin_size=0)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                plotting.main(["--config", "missing", "--stats", "missing", "--output-dir", "missing",
                               "--bin-size", "-1"])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
