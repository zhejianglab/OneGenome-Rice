#!/usr/bin/env python3
"""Portable Wx/NASQ readiness check with actionable, per-resource recovery steps.

Default checks are read-only: no model is loaded and no files are downloaded,
converted, reindexed or overwritten without an explicit preparation flag.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import importlib.util
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import urllib.request

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS / 'wx'))
sys.path.insert(0, str(SCRIPTS / 'wx' / 'lib'))
from config_utils import load_config as load_wx, resolve_path
from env_check import prepare_reference
from validate_inputs import validate_inputs, annotation_release

RESOURCES = {
    'model_repo': 'ZhejiangLab/OneGenome-Rice',
    'model_revision': '6d358801465c3664771a072ec1773e408e2c006b',
    'model_page': 'https://huggingface.co/ZhejiangLab/OneGenome-Rice',
    'reference_url': 'https://rice.uga.edu/osa1r7_download/osa1_r7.asm.fa.gz',
    'annotation_url': 'https://rice.uga.edu/osa1r7_download/osa1_r7.all_models.gff3.gz',
    'annotation_page': 'https://rice.uga.edu/download_osa1r7.shtml',
}
PIP_NAMES = {'Bio': 'biopython', 'sklearn': 'scikit-learn'}


def local_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def workflow_paths(cfg: dict, root: Path) -> tuple[str, dict[str, Path]]:
    if 'chromosome' in cfg:
        data = cfg['data']
        result = {key: local_path(root, data[key]) for key in ('fasta', 'vcf', 'model', 'annotation_gff')}
        result['phenotype'] = local_path(root, cfg['samples']['phenotype'])
        if data.get('vcf_coverage'):
            result['vcf_coverage'] = local_path(root, data['vcf_coverage'])
        index = data.get('vcf_index')
        result['vcf_index'] = local_path(root, index) if index else next(
            (Path(str(result['vcf'])+s) for s in ('.csi', '.tbi') if Path(str(result['vcf'])+s).is_file()),
            Path(str(result['vcf'])+'.tbi'))
        return 'wx', result
    paths = cfg['paths']
    return 'nasq', {key: local_path(root, paths[field]) for key, field in {
        'fasta':'reference_fasta', 'vcf':'grain_length_vcf', 'vcf_index':'grain_length_vcf_index',
        'phenotype':'grain_length_phenotype', 'regions':'grain_length_regions',
        'annotation_gff':'grain_length_gene_annotation', 'model':'model',
    }.items()}


def check_command(config: Path) -> str:
    return f'CONFIG={shlex.quote(str(config))} bash 0.env_check.sh'


def model_requirements(path: Path) -> list[str]:
    errors = []
    for name in ('config.json', 'tokenizer_config.json'):
        if not (path/name).is_file():
            errors.append(name)
    if not any((path/name).is_file() for name in ('tokenizer.json','vocab.json','tokenizer.model','vocab.txt')):
        errors.append('tokenizer.json (or a supported vocabulary file)')
    weights = list(path.glob('*.safetensors')) + list(path.glob('pytorch_model*.bin'))
    if not weights:
        errors.append('model.safetensors (or all indexed weight shards)')
    for index in ('model.safetensors.index.json','pytorch_model.bin.index.json'):
        if (path/index).is_file():
            try:
                shards = set(json.loads((path/index).read_text())['weight_map'].values())
                if not shards:
                    errors.append(f'empty {index}')
                errors.extend(f'missing weight shard {s}' for s in shards if not (path/s).is_file())
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(f'invalid {index}: {exc}')
    return errors


def missing_guidance(kind: str, path: Path, config: Path, cfg: dict, workflow: str) -> str:
    resources = dict(RESOURCES, **cfg.get('resources', {}))
    command = check_command(config)
    if kind == 'fasta':
        return (f'Source: {resources["reference_url"]}\n'
                f'  Prepare BGZF FASTA + indexes at the path above:\n  {command} --download-reference\n'
                f'  Or use your existing R7 FASTA: {command} --reference-source /path/to/osa1_r7.fa.gz\n'
                '  Preparation normalizes Chr/chr contig prefixes and never overwrites existing targets.')
    if kind == 'fasta_index':
        _, paths = workflow_paths(cfg, config.parent)
        if not paths['fasta'].is_file():
            return f'This index is created together with the missing reference; first run:\n  {command} --download-reference'
        return (f'Build the missing index beside the existing BGZF/plain FASTA:\n  {command} --repair-reference-index\n'
                f'  If it is ordinary gzip, prepare a NEW target with --reference-source; do not overwrite the source.')
    if kind == 'annotation_gff':
        return (f'Source: {resources["annotation_url"]}\n'
                f'  Restore the bundled R7 chromosome GFF, or create it at the configured path:\n  {command} --download-annotation\n'
                '  Use R7, not the legacy chr03.gff3.gz/chr06.gff3.gz R6 files.')
    if kind == 'model':
        return (f'Source: {resources["model_page"]}\n'
                '  Download the complete Hugging Face model/tokenizer snapshot into the directory above, not a nested subdirectory:\n'
                '  python -m pip install "huggingface_hub>=0.34"\n'
                f'  hf download {shlex.quote(resources["model_repo"])} --revision {shlex.quote(resources["model_revision"])} --local-dir {shlex.quote(str(path))}\n'
                '  Alternatively point data.model (Wx) or paths.model (NASQ) to an existing complete snapshot.\n'
                '  Files passing this check do not establish equality with a historical paper checkpoint; record the revision and validate the attention kernel.')
    if kind == 'vcf_coverage':
        return ('Restore Data/wx_alk_context.vcf.gz.coverage.json together with its matching VCF and TBI from the repository.\n'
                '  This manifest binds the exact files to their context coverage and cohort; do not fabricate coverage for the old candidate VCF.')
    if kind == 'vcf_index' and workflow == 'wx' and cfg['data'].get('vcf_scope') == 'context-windows':
        return ('Restore Data/wx_alk_context.vcf.gz.tbi together with the matching VCF and .coverage.json from the repository.\n'
                '  All three files are a hash-bound set; independently replacing an index requires a new validated export.')
    if kind == 'vcf_index':
        return (f'Generate the index for a sorted, BGZF VCF using pysam.tabix_index(..., preset="vcf") or bcftools index;\n'
                '  put the TBI/CSI beside the VCF and update its index path in this config. Do not index ordinary gzip directly.')
    if kind in {'vcf','phenotype','regions'}:
        if workflow == 'wx' and kind == 'phenotype':
            return 'Restore the supplied Data/glutinous.tsv cohort, or set samples.phenotype to a compatible table with matching VCF sample IDs.'
        if workflow == 'wx' and cfg['data'].get('vcf_scope') == 'context-windows':
            return ('Restore Data/wx_alk_context.vcf.gz, its .tbi and .coverage.json from this application in the repository.\n'
                    '  This small 200-sample VCF covers all 18 default Wx/ALK context windows, not just the output intervals.\n'
                    '  For --full-chr6, use a complete source VCF instead; see docs/INPUT_SETUP.md.')
        if workflow == 'nasq':
            return ('This NASQ demo input is distributed in Data/grain_length.vcf.gz (+ .tbi), Data/grain_length.tsv and Data/grain_length_regions.bed.\n'
                    '  Restore the missing file from this application in the repository, or update the grain_length_* path to your own compatible input.\n'
                    '  A BED/phenotype cannot be reconstructed from a model download; sample IDs must match the VCF.')
        return ('Supply the complete Chr6 variant set for the configured cohort, its index and phenotype table; see Data/README.md.\n'
                '  The bundled glutinous.vcf.gz is a historical candidate-region subset, NOT a complete source for the new 32-kb contexts.\n'
                '  No complete public Chr6 VCF download is configured in this application; obtain the matching dataset from the authors or prepare it, then update data.vcf.\n'
                '  Do not set vcf_scope_confirmed=true until completeness is established.')
    return 'Update the corresponding config path or restore this input; see docs/INPUT_SETUP.md.'


def download_annotation(url: str, target: Path, chromosome: str) -> None:
    if target.exists():
        raise FileExistsError(f'refusing to overwrite annotation: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f'.{target.name}.tmp.{os.getpid()}.gz')
    try:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'all_models.gff3.gz'
            urllib.request.urlretrieve(url, source)
            count = 0
            # Match configuration extension; arbitrary existing full GFF paths
            # are preserved by the overwrite refusal above.
            opener = gzip.open if target.suffix == '.gz' else open
            with gzip.open(source,'rt') as inp, opener(temp,'wt') as out:
                out.write('##gff-version 3\n##annotation-source MSU Rice Genome Annotation Project osa1r7\n')
                for line in inp:
                    if line.startswith('#'):
                        continue
                    fields = line.split('\t')
                    if len(fields)>=9 and fields[0].lower().removeprefix('chr') == str(chromosome):
                        if 'osa1r7' not in fields[1].lower() and 'osa1_r7' not in fields[1].lower():
                            raise ValueError('downloaded feature source does not identify R7')
                        out.write(line); count += 1
            if count == 0:
                raise ValueError(f'download contains no chromosome {chromosome} features')
            os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def validate_nasq(cfg: dict, paths: dict[str, Path]) -> None:
    """Read-only indexed Chr3/sample checks; no statistical correctness claim."""
    import pysam
    import pandas as pd
    annotation_release(paths['annotation_gff'])
    chrom = str(cfg.get('workflow',{}).get('grain_length',{}).get('chromosome',3))
    intervals = []
    for line in paths['regions'].read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        row = line.split()
        if len(row)<3 or row[0] != chrom:
            raise ValueError('NASQ BED must use configured numeric chromosome names')
        start,end = int(row[1]),int(row[2])
        if not 0 <= start < end:
            raise ValueError('invalid BED start/end')
        intervals.append((start,end))
    if not intervals:
        raise ValueError('NASQ BED contains no regions')
    with pysam.FastaFile(str(paths['fasta'])) as fasta:
        if chrom not in fasta.references or max(b for a,b in intervals) > fasta.get_reference_length(chrom):
            raise ValueError('reference lacks the numeric Chr3 contig or required interval; use prepared R7 FASTA')
        fasta.fetch(chrom,*intervals[0])
    with pysam.VariantFile(str(paths['vcf']), index_filename=str(paths['vcf_index'])) as vcf:
        if chrom not in vcf.header.contigs:
            raise ValueError('VCF lacks the required chromosome')
        next(vcf.fetch(chrom,*intervals[0]),None)
        sample_ids = set(vcf.header.samples)
    phenotype = pd.read_csv(paths['phenotype'],sep=r'\s+|,',engine='python',dtype=str)
    id_column = next((c for c in ('SampleID','sample_id','Sample_ID','sampleID','ID','id') if c in phenotype),None)
    trait = cfg.get('workflow',{}).get('grain_length',{}).get('phenotype_column','grain_length')
    if id_column is None or trait not in phenotype:
        raise ValueError('NASQ phenotype requires a sample-ID column and configured continuous trait column')
    ids = phenotype[id_column].str.strip()
    if ids.isna().any() or (ids=='').any() or ids.duplicated().any():
        raise ValueError('NASQ phenotype has blank or duplicate sample IDs')
    numeric = pd.to_numeric(phenotype[trait],errors='coerce')
    import numpy as np
    matched = ids.isin(sample_ids) & np.isfinite(numeric)
    if matched.sum() < 3:
        raise ValueError('fewer than 3 finite phenotype samples match the VCF')
    print(f'[OK] NASQ indexed inputs: {len(intervals)} regions, {int(matched.sum())} matched finite phenotypes; {len(ids)-int(matched.sum())} excluded')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--download-reference',action='store_true')
    parser.add_argument('--reference-source',type=Path)
    parser.add_argument('--repair-reference-index',action='store_true')
    parser.add_argument('--download-annotation',action='store_true')
    parser.add_argument('--skip-model',action='store_true')
    parser.add_argument('--no-runtime-dependency-check',action='store_true')
    args=parser.parse_args(argv)
    config=Path(args.config).resolve()
    try:
        cfg=json.loads(config.read_text());root=config.parent
        workflow,paths=workflow_paths(cfg,root)
    except (OSError,ValueError,KeyError) as exc:
        print(f'[ERROR] Cannot read config: {exc}\nUse wx_config.json (Wx) or grain_length_config.json (NASQ).',file=sys.stderr)
        return 1
    print(f'Workflow: {workflow.upper()} | Config: {config}')
    print('Check is read-only unless an explicit preparation flag is supplied; no model weights are loaded.')
    if config.name.endswith('.local.json'):
        public='wx_config.json' if workflow=='wx' else 'grain_length_config.json'
        print(f'[NOTE] Machine-local config: external paths are not bundled. New users should start with {public}.')
    if args.download_reference and args.reference_source:
        parser.error('choose --download-reference or --reference-source, not both')
    resources=dict(RESOURCES,**cfg.get('resources',{}))
    try:
        if args.reference_source:
            prepare_reference(args.reference_source,paths['fasta'])
        if args.download_reference:
            if paths['fasta'].exists():
                print('[NOTE] Reference exists; no download or overwrite. Use --repair-reference-index if needed.')
            else:
                with tempfile.TemporaryDirectory() as directory:
                    source=Path(directory)/'reference.fa.gz'
                    print(f'Downloading reference: {resources["reference_url"]}',flush=True)
                    urllib.request.urlretrieve(resources['reference_url'],source)
                    prepare_reference(source,paths['fasta'])
        if args.repair_reference_index:
            import pysam
            pysam.faidx(str(paths['fasta']))
        if args.download_annotation:
            if paths['annotation_gff'].exists():
                print('[NOTE] Annotation exists; no download or overwrite.')
            else:
                download_annotation(resources['annotation_url'],paths['annotation_gff'],'6' if workflow=='wx' else '3')
    except Exception as exc:
        print(f'[ERROR] Explicit preparation failed: {exc}',file=sys.stderr)
        print('Existing source files were not replaced. Check the URL/network and choose a new target if preparing a different FASTA.')
        return 1
    problems=[]
    if workflow == 'wx' and cfg.get('analysis',{}).get('mode') == 'full_chr6' and cfg['data'].get('vcf_scope') == 'context-windows':
        problems.append('context subset cannot support full Chr6')
        print('[ERROR] Full Chr6 requires a complete source VCF; the bundled context-window VCF only supports the regional demo. Change data.vcf, data.vcf_index and data.vcf_scope; see docs/INPUT_SETUP.md.')
    def missing(kind,path,detail):
        problems.append(detail)
        print(f'[MISS] {detail}\n  Expected: {path}\n  '+missing_guidance(kind,path,config,cfg,workflow))
    for kind,path in paths.items():
        if kind=='model':
            if args.skip_model:
                print('[SKIP] Model artifacts; this is NOT inference readiness.')
                continue
            missing_files=model_requirements(path)
            if missing_files:
                missing(kind,path,'Model/tokenizer incomplete: '+', '.join(missing_files))
            else:
                print(f'[OK] model/tokenizer artifacts: {path} (monolithic or sharded weights)')
        elif not path.is_file():
            missing(kind,path,kind+' missing')
        else:
            print(f'[OK] {kind}: {path}')
    indexes=['.fai']+(['.gzi'] if paths['fasta'].suffix in {'.gz','.bgz'} else [])
    for suffix in indexes:
        path=Path(str(paths['fasta'])+suffix)
        if not path.is_file():
            missing('fasta_index',path,'FASTA index '+suffix+' missing')
        else:
            print(f'[OK] FASTA index: {path}')
    modules=['pysam','cyvcf2','numpy','pandas','torch','transformers','scipy','matplotlib']
    if workflow=='nasq':
        modules+=['Bio','seaborn','statsmodels','tqdm','sklearn']
    if not args.no_runtime_dependency_check:
        absent=[m for m in modules if importlib.util.find_spec(m) is None]
        if absent:
            problems.append('missing dependencies: '+', '.join(absent))
            packages=[PIP_NAMES.get(m,m) for m in absent if m!='torch']
            print('[MISS] Python modules: '+', '.join(absent))
            if packages:
                print('  Install into the current Python: '+shlex.join([sys.executable,'-m','pip','install']+packages))
            if 'torch' in absent:
                print('  Install the torch build for your accelerator from https://pytorch.org/get-started/locally/ .')
    if not problems:
        try:
            if workflow=='wx':
                validate_inputs(config,not args.no_runtime_dependency_check,not args.skip_model,check_manifests=False)
            else:
                validate_nasq(cfg,paths)
        except Exception as exc:
            problems.append(str(exc));print(f'[ERROR] Content/index validation: {exc}')
            print('  Next: correct the named input/config field; see docs/INPUT_SETUP.md. R7 FASTA/GFF and matching sample IDs are required.')
    elif workflow=='wx' and cfg['data'].get('vcf_scope') == 'whole-chromosome' and cfg.get('data',{}).get('vcf_scope_confirmed') is not True:
        print('[ACTION] data.vcf_scope_confirmed is false: provide a complete source VCF, then confirm it; do not use the old candidate-only VCF.')
    if problems:
        print(f'\nInput check FAILED: {len(problems)} issue(s). Fix the items above, then rerun:\n  {check_command(config)}')
        return 1
    if args.skip_model or args.no_runtime_dependency_check:
        print('\nPartial input check PASSED (requested model/dependency checks were skipped). This is NOT inference readiness.')
    else:
        print('\nInput check PASSED. This checks files/indexes/dependencies, not GPU memory or NASQ statistical validity.')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
