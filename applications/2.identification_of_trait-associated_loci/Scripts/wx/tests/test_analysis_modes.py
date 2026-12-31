import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / 'lib'))
from config_utils import load_config, resolve_path, analysis_intervals, validate_config_values
from generate_windows import configured_manifests, write_manifests, intersects
from merge_stats import bh_finite
from run import full_mode_config
from validate_inputs import validate_inputs
from provenance import ensure_run_manifest
from sequence_builder import ConsensusSequenceBuilder
from chr6_worker import process_tile
from test_public_workflow import fixture, FakeExtractor, ROOT


class AnalysisModesTests(unittest.TestCase):
    def test_public_defaults_have_two_40kb_regions_and_only_context_windows(self):
        cfg = load_config(ROOT / 'wx_config.json')
        self.assertEqual(cfg['analysis']['mode'], 'regions')
        self.assertEqual([b-a for a, b in analysis_intervals(cfg)], [40000, 40000])
        windows, tiles = configured_manifests(cfg)
        self.assertEqual(len(windows), 18)
        self.assertEqual(len(tiles), 2)
        self.assertEqual(sum(t['core_end']-t['core_start'] for t in tiles), 80000)
        full = dict(cfg); full['analysis'] = dict(cfg['analysis'], mode='full_chr6')
        full_windows, _ = configured_manifests(full)
        for tile in tiles:
            expected = [w['window_id'] for w in full_windows
                        if intersects(w['start'], w['end'], tile['core_start'], tile['core_end'])]
            self.assertEqual(tile['window_ids'], expected)
            selected = [w for w in windows if w['window_id'] in expected]
            self.assertLess(min(w['start'] for w in selected), tile['core_start'])
            self.assertGreater(max(w['end'] for w in selected), tile['core_end'])
            self.assertTrue(all(w['end']-w['start'] == 32000 for w in selected))

    def test_explicit_full_config_preserves_original_and_paths_and_selects_full(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = fixture(root)
            cfg = json.loads(source.read_text()); cfg['analysis']['mode'] = 'regions'
            cfg['analysis']['regions'] = [{'name':'a','start':10,'end':28}, {'name':'b','start':68,'end':84}]
            source.write_text(json.dumps(cfg)); before = source.read_bytes()
            demo = load_config(source)
            effective = full_mode_config(str(source)); full = load_config(effective)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(full['analysis']['mode'], 'full_chr6')
            self.assertEqual(resolve_path(full, full['data']['fasta']), root / 'reference.fa')
            self.assertNotEqual(resolve_path(full, full['windows']['bed']), resolve_path(demo, demo['windows']['bed']))
            self.assertNotEqual(resolve_path(full, full['output']['run_root']), resolve_path(demo, demo['output']['run_root']))
            self.assertEqual(analysis_intervals(full), [(0,96)])
            self.assertEqual(len(configured_manifests(full)[0]), 9)
            self.assertEqual(full_mode_config(str(source)).read_bytes(), effective.read_bytes())

    def test_regions_end_to_end_sparse_merge_bh_gene_coordinates_and_public_entry(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); config = fixture(root)
            cfg = json.loads(config.read_text()); cfg['analysis']['mode'] = 'regions'
            cfg['analysis']['regions'] = [{'name':'a','start':18,'end':28}, {'name':'b','start':68,'end':78}]
            config.write_text(json.dumps(cfg))
            with (root / 'genes.gff3').open('a') as f:
                f.write('6\tMSU_osa1r7\tgene\t70\t78\t.\t+\t.\tID=LOC_Os06g12450\n')
            write_manifests(config); validate_inputs(config)
            cfg = load_config(config); windows, tiles = configured_manifests(cfg)
            run = root / 'region_run'; ensure_run_manifest(cfg, run)
            with ConsensusSequenceBuilder(root/'reference.fa', root/'variants.vcf.gz', root/'phenotype.tsv', expected_samples=4) as builder:
                for tile in tiles:
                    process_tile(tile, {w['window_id']:w for w in windows}, builder, FakeExtractor(), cfg, run)
            result = subprocess.run([sys.executable, str(ROOT/'Scripts/glutinous_pipeline.py'), '--config', str(config),
                                     '--stage','merge','--run-root',str(run)], check=True, capture_output=True, text=True)
            expected = np.r_[np.arange(19,29), np.arange(69,79)]
            with np.load(run/'chr6_stats.npz') as stats:
                np.testing.assert_array_equal(stats['positions'], expected)
                for direction in ('fwd','rev','sum'):
                    self.assertEqual(stats[f'{direction}_mwu_p'].shape, (20,))
                    self.assertTrue(np.isfinite(stats[f'{direction}_mwu_p']).all())
                    np.testing.assert_allclose(stats[f'{direction}_bh_q'], bh_finite(stats[f'{direction}_mwu_p']))
            summary = json.loads((run/'chr6_stats.summary.json').read_text())
            self.assertEqual(summary['position_count'], 20)
            self.assertEqual(summary['analysis_mode'], 'regions')
            self.assertIn('NOT chromosome-wide', summary['bh_scope'])
            self.assertEqual(summary['output_intervals_bed'], [[18,28],[68,78]])
            import csv
            with (run/'chr6_gene_summary.tsv').open() as f:
                rows = list(csv.DictReader(f, delimiter='\t'))
            alk = [r for r in rows if r['alias']=='ALK']
            self.assertEqual(len(alk), 3)
            self.assertTrue(all(int(r['n_tested'])==9 for r in alk))
            self.assertFalse((run/'figures/chr6_raw_mwu_landscape.png').exists())
            self.assertTrue((run/'figures/ALK_40kb_raw_mwu.png').exists())

    def test_invalid_overlap_or_bounds_rejected(self):
        cfg = load_config(ROOT/'wx_config.json')
        cfg['analysis']['regions'] = [{'start':10,'end':30},{'start':20,'end':50}]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_config_values(cfg)
        cfg['analysis']['regions'] = [{'start':-1,'end':50}]
        with self.assertRaisesRegex(ValueError, 'region BED'):
            validate_config_values(cfg)

if __name__ == '__main__':
    unittest.main()
