import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / 'lib'))
from config_utils import load_config, read_tiles, read_windows, validate_config_values
from generate_windows import write_manifests
from validate_inputs import validate_inputs, validate_manifests, annotation_release
from provenance import ensure_run_manifest
from sequence_builder import ConsensusSequenceBuilder
from aggregation import uniform_causal_expectation
from chr6_worker import process_tile
from run import selected_gpus
from retention_diagnostic import retention_fractions
from env_check import prepare_reference
from summarize_genes import finite_summary


class FakeExtractor:
    def score_same_length_sequences(self, sequences, horizon, include_self, block_rows, batch_size):
        # Uniform normalized attention is exactly one; this tests the pipeline,
        # not the biological signal or a pretrained checkpoint.
        return [uniform_causal_expectation(len(s), horizon, True).astype('float32') for s in sequences]


def fixture(root):
    import pysam
    cfg = json.loads((ROOT / 'wx_config.json').read_text())
    cfg['analysis']['mode'] = 'full_chr6'
    cfg['chromosome']['analysis_length'] = 96
    cfg['windows'].update(length=32, stride=8, bed='windows.bed', tiles_tsv='tiles.tsv')
    cfg['attention']['horizon'] = 16
    cfg['tiling'].update(tile_size=32, order='coordinate')
    cfg['runtime'].update(block_rows=8, torch_dtype='float32')
    cfg['samples'].update(phenotype='phenotype.tsv', count=4)
    cfg['data'].update(fasta='reference.fa', vcf='variants.vcf.gz', annotation_gff='genes.gff3', model='model',
                       vcf_scope_confirmed=True, vcf_index=None, vcf_scope='whole-chromosome', vcf_coverage=None)
    (root / 'reference.fa').write_text('>6\n' + 'A' * 96 + '\n')
    pysam.faidx(str(root / 'reference.fa'))
    (root / 'phenotype.tsv').write_text('SampleID\tTrait\ns0\t0\ns1\t0\ns2\t1\ns3\t1\n')
    (root / 'genes.gff3').write_text('##gff-version 3\n6\tMSU_osa1r7\tgene\t10\t20\t.\t+\t.\tID=LOC_Os06g04200\n')
    (root / 'model').mkdir()
    for name, value in [('config.json', '{}'), ('tokenizer_config.json', '{}'), ('vocab.json', '{}'), ('model.safetensors', '')]:
        (root / 'model' / name).write_text(value)
    (root / 'variants.vcf').write_text('##fileformat=VCFv4.2\n##contig=<ID=6,length=96>\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\ts2\ts3\n'
        '6\t5\t.\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1\t1/1\t./.\n'
        '6\t20\t.\tA\tATT\t.\tPASS\t.\tGT\t0/0\t0/0\t1/1\t0/0\n')
    pysam.tabix_compress(str(root / 'variants.vcf'), str(root / 'variants.vcf.gz'))
    pysam.tabix_index(str(root / 'variants.vcf.gz'), preset='vcf')
    path = root / 'config.json'; path.write_text(json.dumps(cfg))
    write_manifests(path)
    return path


class PublicWorkflowTests(unittest.TestCase):
    def test_validation_real_indexed_builder_resume_merge_and_plot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); config = fixture(root)
            validate_inputs(config)
            cfg = load_config(config)
            run = root / 'run'
            manifest = ensure_run_manifest(cfg, run)
            windows = {w['window_id']: w for w in read_windows(Path(cfg['windows']['bed']) if Path(cfg['windows']['bed']).is_absolute() else root / cfg['windows']['bed'])}
            tiles = read_tiles(root / cfg['windows']['tiles_tsv'])
            with ConsensusSequenceBuilder(root / 'reference.fa', root / 'variants.vcf.gz', root / 'phenotype.tsv', expected_samples=4) as builder:
                records = builder.build_window(0, 32)
                self.assertEqual(records[1].sequence[4], 'G')
                self.assertEqual(records[3].sequence[4], 'N')
                self.assertEqual(len(records[2].sequence), 34)
                self.assertEqual(len(builder.build_window(64, 96)), 4)
                for tile in tiles:
                    process_tile(tile, windows, builder, FakeExtractor(), cfg, run)
                before = (run / 'tiles/tile_0000/metadata.json').read_bytes()
                process_tile(tiles[0], windows, builder, FakeExtractor(), cfg, run)
                self.assertEqual(before, (run / 'tiles/tile_0000/metadata.json').read_bytes())
            ensure_run_manifest(load_config(config), run)
            subprocess.run([sys.executable, str(ROOT / 'Scripts/glutinous_pipeline.py'),
                            '--config', str(config), '--stage', 'merge', '--run-root', str(run)],
                           check=True, capture_output=True, text=True)
            self.assertTrue((run / 'figures/plot_manifest.json').is_file())
            with np.load(run / 'chr6_stats.npz') as stats:
                np.testing.assert_array_equal(stats['positions'], np.arange(1, 97))
                self.assertTrue(np.isnan(stats['fwd_mwu_p'][-1]))
                self.assertTrue(np.isnan(stats['rev_mwu_p'][0]))
                self.assertTrue(np.isfinite(stats['sum_mwu_p'][40]))
                self.assertAlmostEqual(stats['fwd_group0_mean'][10], 1.0)
            summary = json.loads((run / 'chr6_stats.summary.json').read_text())
            self.assertEqual(summary['run_fingerprint'], manifest['fingerprint'])
            self.assertEqual(summary['tile_count'], 3)
            self.assertTrue((run / 'chr6_gene_summary.tsv').is_file())
            self.assertTrue(list((run / 'figures').glob('*.png')))
            changed = copy.deepcopy(cfg); changed['attention']['horizon'] = 15
            with self.assertRaisesRegex(ValueError, 'fingerprint differs'):
                ensure_run_manifest(changed, run)

    def test_complete_vcf_declaration_and_annotation_are_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); config = fixture(root)
            cfg = json.loads(config.read_text()); cfg['data']['vcf_scope_confirmed'] = False
            config.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, 'vcf_scope_confirmed'):
                validate_inputs(config)
            (root / 'genes.gff3').write_text('##MSU osa1r6\n')
            with self.assertRaisesRegex(ValueError, 'R6'):
                annotation_release(root / 'genes.gff3')

    def test_manifest_membership_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); config = fixture(root)
            file = root / load_config(config)['windows']['tiles_tsv']
            file.write_text(file.read_text().replace('chr6_w00000000_00000032', 'unknown', 1))
            with self.assertRaisesRegex(ValueError, 'manifest differs'):
                validate_manifests(load_config(config))

    def test_gene_summary_preserves_finite_tests_with_undefined_effect(self):
        summary = finite_summary(np.array([0.01, 0.5, np.nan]), np.array([np.nan, 2.0, np.nan]))
        self.assertEqual(summary['n_tested'], 2)
        self.assertEqual(summary['n_finite_effect'], 1)
        self.assertAlmostEqual(summary['min_bh_q'], 0.01)
        self.assertAlmostEqual(summary['max_abs_d'], 2.0)

    def test_scheduler_logical_gpu_mapping(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '3,7'}):
            self.assertEqual(selected_gpus(None), ['3', '7'])
            self.assertEqual(selected_gpus('1,0'), ['7', '3'])
            with self.assertRaises(ValueError): selected_gpus('0,0')
            with self.assertRaises(ValueError): selected_gpus('3')

    def test_reference_preparation_normalizes_contigs_without_overwrite(self):
        import pysam
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root / 'source.fa'; target = root / 'new.fa.gz'
            source.write_text('>Chr6 annotation\nACGT\n')
            prepare_reference(source, target)
            with pysam.FastaFile(str(target)) as f:
                self.assertEqual(f.fetch('6'), 'ACGT')
            self.assertEqual(source.read_text(), '>Chr6 annotation\nACGT\n')
            with self.assertRaises(FileExistsError): prepare_reference(source, target)

    def test_retention_definitions_and_full_horizon_mask(self):
        got = retention_fractions([2, 1, 1, 1], [4, 4, 2, 1], 2)
        np.testing.assert_allclose(got[:2], [.5, .25])
        self.assertTrue(np.isnan(got[2:]).all())
        ratios = retention_fractions([1, 1], [2, 4], 0)
        self.assertAlmostEqual(float(np.mean(ratios)), 0.375)
        self.assertNotAlmostEqual(float(np.mean(ratios)), 2 / 6)
        np.testing.assert_allclose(retention_fractions([2, 1], [4, 2], 2, False), [.5, .5])
        with self.assertRaises(ValueError): retention_fractions([2], [1], 0)

    def test_bounded_config_values_reject_zero_stride_without_division_error(self):
        cfg = json.loads((ROOT / 'wx_config.json').read_text()); cfg['windows']['stride'] = 0
        with self.assertRaises(ValueError): validate_config_values(cfg)

if __name__ == '__main__':
    unittest.main()
