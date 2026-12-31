import contextlib
import io
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT/'Scripts'
sys.path.insert(0,str(SCRIPTS))
import check_inputs as checks


class InputSetupTests(unittest.TestCase):
    def config_fixture(self, root, name='grain_length_config.json'):
        cfg=json.loads((ROOT/name).read_text())
        config=root/name;config.write_text(json.dumps(cfg))
        return config

    def run_check(self, config, *args):
        return subprocess.run([sys.executable,str(SCRIPTS/'check_inputs.py'),'--config',str(config),*args],
                              capture_output=True,text=True)

    def test_clean_clone_nasq_has_actionable_paths_and_is_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=self.config_fixture(root)
            before={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            result=self.run_check(config)
            self.assertEqual(result.returncode,1)
            self.assertIn('Workflow: NASQ',result.stdout)
            self.assertIn('Expected: '+str(root/'Data/OneGenomeRice_model'),result.stdout)
            self.assertIn('hf download ZhejiangLab/OneGenome-Rice --revision ',result.stdout)
            self.assertIn('--download-reference',result.stdout)
            self.assertIn('--download-annotation',result.stdout)
            self.assertIn('R7, not the legacy',result.stdout)
            self.assertNotIn('[OK] vcf: '+str(root/'Data/glutinous.vcf.gz'),result.stdout)
            self.assertNotIn('/Workspace/lidongxu',result.stdout)
            self.assertNotIn('Traceback',result.stderr)
            self.assertEqual(before,{p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_wx_does_not_invent_a_complete_vcf_download(self):
        with tempfile.TemporaryDirectory() as directory:
            config=self.config_fixture(Path(directory),'wx_config.json')
            cfg=json.loads(config.read_text());cfg['data'].update(vcf_scope='whole-chromosome',vcf_scope_confirmed=False,vcf='Data/full_missing.vcf.gz',vcf_coverage=None)
            config.write_text(json.dumps(cfg))
            result=self.run_check(config)
            self.assertEqual(result.returncode,1)
            self.assertIn('No complete public Chr6 VCF download is configured',result.stdout)
            self.assertIn('vcf_scope_confirmed is false',result.stdout)
            self.assertIn('do not use the old candidate-only VCF',result.stdout)

    def test_model_shards_checked_not_just_monolithic_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            model=Path(directory)
            for name in ('config.json','tokenizer_config.json','tokenizer.json'):
                (model/name).write_text('{}')
            (model/'model-00001-of-00002.safetensors').write_bytes(b'fixture')
            (model/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'a':'model-00001-of-00002.safetensors','b':'model-00002-of-00002.safetensors'}}))
            self.assertIn('missing weight shard model-00002-of-00002.safetensors',checks.model_requirements(model))
            (model/'model-00002-of-00002.safetensors').write_bytes(b'fixture')
            self.assertEqual(checks.model_requirements(model),[])

    def test_reference_prepare_is_explicit_and_never_overwrites(self):
        import pysam
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=self.config_fixture(root)
            source=root/'source.fa';source.write_text('>Chr3\nACGTACGT\n')
            result=self.run_check(config,'--reference-source',str(source))
            self.assertEqual(result.returncode,1)  # other prerequisites still absent
            target=root/'Data/osa1_r7.asm.fa.gz'
            self.assertTrue(target.is_file())
            with pysam.FastaFile(str(target)) as fasta:
                self.assertEqual(fasta.fetch('3'),'ACGTACGT')
            before=target.read_bytes()
            second=self.run_check(config,'--reference-source',str(source))
            self.assertEqual(second.returncode,1)
            self.assertIn('refusing to overwrite',second.stderr)
            self.assertEqual(target.read_bytes(),before)
            self.assertEqual(source.read_text(),'>Chr3\nACGTACGT\n')

    def test_annotation_preparation_filters_chromosome_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source.gz';target=root/'Chr3.gff3.gz'
            with gzip.open(source,'wt') as f:
                f.write('##gff-version 3\nChr3\tMSU_osa1r7\tgene\t1\t8\t.\t+\t.\tID=test3\nChr6\tMSU_osa1r7\tgene\t1\t8\t.\t+\t.\tID=test6\n')
            def fake_download(url,dest):
                shutil.copyfile(source,dest)
            with patch.object(checks.urllib.request,'urlretrieve',side_effect=fake_download):
                checks.download_annotation('https://example.invalid/fixture.gz',target,'3')
                before=target.read_bytes()
                with self.assertRaises(FileExistsError):
                    checks.download_annotation('https://example.invalid/fixture.gz',target,'3')
                self.assertEqual(target.read_bytes(),before)
            with gzip.open(target,'rt') as f:
                text=f.read()
            self.assertIn('MSU_osa1r7',text)
            self.assertIn('test3',text)
            self.assertNotIn('test6',text)

    def test_config_missing_shell_reports_public_configs_without_traceback(self):
        import os
        env=dict(os.environ,CONFIG='/nonexistent/fixture.local.json')
        result=subprocess.run(['bash',str(ROOT/'0.env_check.sh')],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,1)
        self.assertIn('grain_length_config.json',result.stderr)
        self.assertIn('Configuration file not found',result.stderr)
        self.assertNotIn('Traceback',result.stderr)

    def test_missing_import_is_mapped_to_installable_package(self):
        with tempfile.TemporaryDirectory() as directory:
            config=self.config_fixture(Path(directory))
            output=io.StringIO()
            def availability(name):
                return None if name in {'sklearn','Bio'} else object()
            with patch.object(checks.importlib.util,'find_spec',side_effect=availability), contextlib.redirect_stdout(output):
                status=checks.main(['--config',str(config)])
            self.assertEqual(status,1)
            self.assertIn('scikit-learn',output.getvalue())
            self.assertIn('biopython',output.getvalue())
            self.assertIn('-m pip install',output.getvalue())

    def test_local_path_note_and_default_nasq_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=self.config_fixture(root)
            target=root/'grain_length_config.local.json';source.rename(target)
            result=self.run_check(target)
            self.assertIn('Machine-local config',result.stdout)
            self.assertIn('New users should start with grain_length_config.json',result.stdout)
        self.assertIn('/grain_length_config.json', (ROOT/'1.grain_length.sh').read_text())

if __name__=='__main__':
    unittest.main()
