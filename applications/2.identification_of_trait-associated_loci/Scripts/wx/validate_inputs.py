#!/usr/bin/env python3
"""Validate indexed inputs, complete-VCF declaration, R7 annotation and manifests."""
from __future__ import annotations
import argparse
import csv
import gzip
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / 'lib'))
from config_utils import load_config, read_tiles, read_windows, resolve_path, validate_config_values
from generate_windows import configured_manifests
from vcf_scope import validate_vcf_scope


def annotation_release(path: Path) -> None:
    opener = gzip.open if path.suffix == '.gz' else open
    r7 = False
    with opener(path, 'rt') as handle:
        for line in handle:
            lower = line.lower()
            if 'osa1r6' in lower or 'osa1_r6' in lower:
                raise ValueError('R6 annotation cannot be used with the R7 reference; use Data/osa1_r7.Chr6.gff3.gz')
            if 'osa1r7' in lower or 'osa1_r7' in lower:
                r7 = True
    if not r7:
        raise ValueError('annotation release is not identifiable as OSA1/R7; supply a matching documented R7 GFF')


def validate_manifests(cfg: dict) -> None:
    expected_windows, expected_tiles = configured_manifests(cfg)
    actual_windows = read_windows(resolve_path(cfg, cfg['windows']['bed']))
    actual_tiles = read_tiles(resolve_path(cfg, cfg['windows']['tiles_tsv']))
    if actual_windows != expected_windows:
        raise ValueError('window manifest differs from configured windows; regenerate it')
    keys = ('tile_id', 'chrom', 'core_start', 'core_end', 'fwd_window_ids', 'rev_window_ids', 'window_ids')
    if [{k: t[k] for k in keys} for t in actual_tiles] != [{k: t[k] for k in keys} for t in expected_tiles]:
        raise ValueError('tile manifest differs from configured tile bounds/window memberships; regenerate it')


def validate_inputs(config_path: str | Path, require_runtime_dependencies: bool = True,
                    require_model: bool = True, check_manifests: bool = True) -> list[str]:
    cfg = load_config(config_path)
    validate_config_values(cfg)
    errors, notes = [], []
    def check(label: str, path: Path) -> bool:
        if not path.is_file():
            errors.append(f'{label} missing: {path}')
            return False
        return True
    data = cfg['data']
    if data.get('vcf_scope') == 'whole-chromosome' and data.get('vcf_scope_confirmed') is not True:
        errors.append('Set data.vcf_scope_confirmed=true ONLY after confirming this VCF contains the complete chromosome variant set; the bundled glutinous.vcf.gz is a candidate-region subset')
    fasta, vcf, annotation = (resolve_path(cfg, data[k]) for k in ('fasta', 'vcf', 'annotation_gff'))
    phenotype = resolve_path(cfg, cfg['samples']['phenotype'])
    for label, path in [('FASTA', fasta), ('VCF', vcf), ('phenotype', phenotype), ('annotation', annotation)]:
        check(label, path)
    check('FASTA index', Path(str(fasta) + '.fai'))
    if fasta.suffix in {'.gz', '.bgz'}:
        check('FASTA BGZF index', Path(str(fasta) + '.gzi'))
    index_value = data.get('vcf_index')
    candidates = [resolve_path(cfg, index_value)] if index_value else [Path(str(vcf) + '.csi'), Path(str(vcf) + '.tbi')]
    index = next((p for p in candidates if p.is_file()), candidates[0])
    check('VCF CSI/TBI index', index)
    if data.get('vcf_scope') == 'context-windows':
        coverage = resolve_path(cfg, data['vcf_coverage'])
        check('VCF coverage manifest', coverage)
        if vcf.is_file() and index.is_file() and coverage.is_file() and phenotype.is_file():
            try:
                validate_vcf_scope(cfg, vcf, index)
            except Exception as exc:
                errors.append(f'VCF coverage: {exc}')
    if data.get('vcf_scope') == 'whole-chromosome' and data.get('vcf_scope_confirmed') is True and vcf.is_file() and index.is_file():
        try:
            validate_vcf_scope(cfg, vcf, index)
        except Exception as exc:
            errors.append(f'VCF scope: {exc}')
    if annotation.is_file():
        try:
            annotation_release(annotation)
        except Exception as exc:
            errors.append(f'annotation: {exc}')
    if require_model:
        model = resolve_path(cfg, data['model'])
        for name in ('config.json', 'tokenizer_config.json'):
            check(f'model {name}', model / name)
        if not any((model / name).is_file() for name in ('tokenizer.json', 'vocab.json', 'tokenizer.model', 'vocab.txt')):
            errors.append(f'tokenizer vocabulary missing in {model}')
        weights = list(model.glob('*.safetensors')) + list(model.glob('pytorch_model*.bin'))
        if not weights:
            errors.append(f'model weights missing in {model}; monolithic and sharded weights are both supported')
        for name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
            if (model / name).is_file():
                try:
                    for shard in set(json.loads((model / name).read_text())['weight_map'].values()):
                        check('model weight shard', model / shard)
                except Exception as exc:
                    errors.append(f'invalid model shard index: {exc}')
    try:
        import pysam
    except ImportError:
        errors.append('pysam is required to validate indexed FASTA and VCF')
        pysam = None
    contig = str(cfg['chromosome']['contig'])
    length = int(cfg['chromosome']['analysis_length'])
    if pysam and fasta.is_file():
        try:
            with pysam.FastaFile(str(fasta)) as f:
                if contig not in f.references or f.get_reference_length(contig) < length:
                    raise ValueError(f'FASTA lacks contig {contig} with at least {length} bases; rename contigs explicitly if needed')
                if f.get_reference_length(contig) > length:
                    notes.append('FASTA extends beyond the configured analysis end; those terminal bases are not analyzed')
        except Exception as exc:
            errors.append(f'FASTA: {exc}')
    vcf_samples = set()
    if pysam and vcf.is_file():
        try:
            with pysam.VariantFile(str(vcf), index_filename=str(index)) as v:
                if contig not in v.header.contigs or v.header.contigs[contig].length is None or v.header.contigs[contig].length < length:
                    raise ValueError('VCF contig header must declare a length >= the analysis end')
                vcf_samples = set(v.header.samples)
                # Fetch forces indexed random access even if this interval has no variants.
                next(v.fetch(contig, 0, min(length, int(cfg['windows']['length']))), None)
        except Exception as exc:
            errors.append(f'indexed VCF: {exc}')
    if phenotype.is_file():
        try:
            with phenotype.open() as handle:
                reader = csv.DictReader(handle, delimiter='\t')
                sc, tc = cfg['samples']['sample_id_column'], cfg['samples']['trait_column']
                if not reader.fieldnames or sc not in reader.fieldnames or tc not in reader.fieldnames:
                    raise ValueError('phenotype column names do not match config')
                rows = list(reader)
                if any(not (r.get(sc) or '').strip() or not (r.get(tc) or '').strip() for r in rows):
                    raise ValueError('phenotype has blank sample IDs or labels; supply a complete explicit analysis cohort')
                ids = [r[sc].strip() for r in rows]
                values = [float(r[tc]) for r in rows]
                import math
                if any(not math.isfinite(v) for v in values):
                    raise ValueError('phenotype contains non-finite labels')
                groups = Counter(values)
                if len(groups) != 2 or min(groups.values()) < 2:
                    raise ValueError('binary comparison requires two numeric groups with >=2 samples each')
                if len(ids) != int(cfg['samples']['count']) or len(ids) != len(set(ids)):
                    raise ValueError('phenotype count mismatch or duplicate SampleID')
                if vcf_samples and set(ids) - vcf_samples:
                    raise ValueError(f'{len(set(ids) - vcf_samples)} phenotype samples absent from VCF')
        except Exception as exc:
            errors.append(f'phenotype: {exc}')
    if require_runtime_dependencies:
        for module in ('cyvcf2', 'torch', 'transformers', 'scipy', 'matplotlib'):
            if importlib.util.find_spec(module) is None:
                errors.append(f'missing Python module: {module}')
    if check_manifests:
        try:
            validate_manifests(cfg)
        except Exception as exc:
            errors.append(f'manifests: {exc}')
    if errors:
        raise ValueError('Input validation failed:\n- ' + '\n- '.join(errors))
    for note in notes:
        print('NOTE: ' + note, file=sys.stderr)
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(SCRIPT_DIR.parents[1] / 'wx_config.json'))
    parser.add_argument('--no-runtime-dependency-check', action='store_true')
    parser.add_argument('--skip-model', action='store_true', help='input checks only, not inference readiness')
    args = parser.parse_args()
    validate_inputs(args.config, not args.no_runtime_dependency_check, not args.skip_model, check_manifests=False)
    print('Input validation OK')

if __name__ == '__main__':
    main()
