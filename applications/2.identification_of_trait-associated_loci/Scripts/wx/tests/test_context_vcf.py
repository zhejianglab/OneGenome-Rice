import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

SCRIPTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SCRIPTS));sys.path.insert(0,str(SCRIPTS/'lib'))
from test_public_workflow import fixture, ROOT
from config_utils import load_config
from generate_windows import configured_manifests, write_manifests
from export_demo_vcf import export_demo
from validate_inputs import validate_inputs
from sequence_builder import ConsensusSequenceBuilder
from vcf_scope import validate_vcf_scope, require_context_coverage, sha256_file


def make_export(root):
    config=fixture(root)
    cfg=json.loads(config.read_text());cfg['analysis'].update(mode='regions',regions=[{'name':'toy','start':18,'end':28}])
    config.write_text(json.dumps(cfg));write_manifests(config)
    target=root/'demo.vcf.gz'
    meta=export_demo(config,root/'variants.vcf.gz',target,confirm_complete_source=True)
    cfg['data'].update(vcf='demo.vcf.gz',vcf_index='demo.vcf.gz.tbi',vcf_scope='context-windows',vcf_coverage='demo.vcf.gz.coverage.json')
    config.write_text(json.dumps(cfg))
    return config,target,meta


class ContextVCFTests(unittest.TestCase):
    def test_gt_phase_and_all_window_sequences_equal_source(self):
        import pysam
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config,target,meta=make_export(root)
            self.assertEqual(meta['coverage_bed'],[[0,56]])
            self.assertEqual(meta['record_count'],2)
            with pysam.VariantFile(str(root/'variants.vcf.gz')) as source,pysam.VariantFile(str(target)) as subset:
                originals=list(source.fetch('6',0,56));exported=list(subset.fetch('6',0,56))
                self.assertEqual(len(originals),len(exported))
                for a,b in zip(originals,exported):
                    self.assertEqual((a.pos,a.ref,a.alts),(b.pos,b.ref,b.alts))
                    self.assertEqual(list(b.format),['GT'])
                    for sample in subset.header.samples:
                        self.assertEqual(a.samples[sample]['GT'],b.samples[sample]['GT'])
                        self.assertEqual(a.samples[sample].phased,b.samples[sample].phased)
            validate_inputs(config)
            with ConsensusSequenceBuilder(root/'reference.fa',root/'variants.vcf.gz',root/'phenotype.tsv',expected_samples=4) as a, ConsensusSequenceBuilder(root/'reference.fa',target,root/'phenotype.tsv',expected_samples=4,coverage_manifest_path=root/'demo.vcf.gz.coverage.json') as b:
                windows,_=configured_manifests(load_config(config))
                for window in windows:
                    original=a.build_window(window['start'],window['end']); exported=b.build_window(window['start'],window['end'])
                    for x,y in zip(original,exported):
                        self.assertEqual(x.sample_id,y.sample_id)
                        self.assertEqual(x.sequence,y.sequence)
                        np.testing.assert_array_equal(x.positions,y.positions)
                with self.assertRaisesRegex(ValueError,'outside declared VCF'):
                    b.build_window(60,92)

    def test_hash_binding_and_wider_region_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config,target,meta=make_export(root);cfg=load_config(config)
            validate_vcf_scope(cfg,target,root/'demo.vcf.gz.tbi')
            cfg['analysis']['regions']=[{'start':68,'end':78}]
            with self.assertRaisesRegex(ValueError,'does not cover'):
                validate_vcf_scope(cfg,target,root/'demo.vcf.gz.tbi')
            cfg=load_config(config)
            with (root/'demo.vcf.gz.tbi').open('ab') as out:out.write(b'changed')
            with self.assertRaisesRegex(ValueError,'SHA256'):
                validate_vcf_scope(cfg,target,root/'demo.vcf.gz.tbi')

    def test_full_mode_rejects_subset_even_if_header_declares_full_length(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config,target,meta=make_export(root);cfg=load_config(config)
            cfg['analysis']['mode']='full_chr6'
            with self.assertRaisesRegex(ValueError,'cannot be used for full Chr6'):
                validate_vcf_scope(cfg,target,root/'demo.vcf.gz.tbi')

    def test_mislabeling_export_as_whole_chromosome_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config,target,meta=make_export(root);cfg=load_config(config)
            cfg['analysis']['mode']='full_chr6'
            cfg['data'].update(vcf_scope='whole-chromosome',vcf_scope_confirmed=True,vcf_coverage=None)
            with self.assertRaisesRegex(ValueError,'NOT a whole-chromosome'):
                validate_vcf_scope(cfg,target,root/'demo.vcf.gz.tbi')
            with self.assertRaisesRegex(ValueError,'already a context subset'):
                export_demo(config,target,root/'other.vcf.gz',confirm_complete_source=True)

    def test_export_requires_complete_source_declaration_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config,target,meta=make_export(root)
            with self.assertRaisesRegex(ValueError,'confirm-complete-source'):
                export_demo(config,root/'variants.vcf.gz',root/'other.vcf.gz')
            before=target.read_bytes()
            with self.assertRaises(FileExistsError):
                export_demo(config,root/'variants.vcf.gz',target,confirm_complete_source=True)
            self.assertEqual(before,target.read_bytes())

    def test_bundled_demo_has_required_cohort_and_all_18_contexts(self):
        import pysam
        cfg=load_config(ROOT/'wx_config.json')
        target=ROOT/cfg['data']['vcf'];index=ROOT/cfg['data']['vcf_index']
        validate_vcf_scope(cfg,target,index)
        meta=json.loads((ROOT/cfg['data']['vcf_coverage']).read_text())
        self.assertEqual(meta['sample_count'],200)
        self.assertEqual(meta['record_count'],3434)
        self.assertEqual(meta['coverage_bed'],[[1720000,1816000],[6704000,6800000]])
        self.assertEqual(len(meta['context_windows']),18)
        with pysam.VariantFile(str(target)) as v:
            self.assertEqual(len(v.header.samples),200)
            self.assertEqual(sum(1 for r in v.fetch('6')),3434)
        self.assertEqual(sha256_file(target),meta['vcf_sha256'])
        require_context_coverage(cfg,[(1752000,1784000)])
        with self.assertRaisesRegex(ValueError,'outside declared VCF'):
            require_context_coverage(cfg,[(3000000,3040000)])

if __name__=='__main__':unittest.main()
