"""Validate complete-chromosome or hash-bound context-subset VCF coverage."""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
from config_utils import analysis_mode, resolve_path


def sha256_file(path: Path) -> str:
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def merge_intervals(intervals):
    merged=[]
    for a,b in sorted((int(a),int(b)) for a,b in intervals):
        if not 0<=a<b:raise ValueError('invalid VCF coverage interval')
        if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    return merged


def require_context_coverage(cfg: dict, intervals) -> None:
    if cfg['data'].get('vcf_scope') != 'context-windows':
        return
    meta=json.loads(resolve_path(cfg,cfg['data']['vcf_coverage']).read_text())
    coverage=merge_intervals(meta['coverage_bed'])
    missing=[(a,b) for a,b in intervals if not any(x<=a and b<=y for x,y in coverage)]
    if missing:
        raise ValueError(f'{len(missing)} requested windows lie outside declared VCF context coverage; first={missing[0]}. Diagnostics with control regions require a wider subset or the full source VCF')


def validate_vcf_scope(cfg: dict, vcf_path: Path, index_path: Path) -> None:
    scope=cfg['data'].get('vcf_scope')
    if scope=='whole-chromosome':
        if cfg['data'].get('vcf_scope_confirmed') is not True:
            raise ValueError('Set data.vcf_scope_confirmed=true ONLY after confirming the whole-chromosome source variant set')
        opener=gzip.open if vcf_path.suffix in {'.gz','.bgz'} else open
        with opener(vcf_path,'rt') as handle:
            for line in handle:
                if line.startswith('##source=') and 'OGR export_demo_vcf.py' in line:
                    raise ValueError('known exported context subset is NOT a whole-chromosome VCF; changing scope flags cannot expand its coverage')
                if line.startswith('#CHROM'):
                    break
        return
    if scope!='context-windows':
        raise ValueError('unsupported data.vcf_scope')
    if analysis_mode(cfg)=='full_chr6':
        raise ValueError('context-windows VCF cannot be used for full Chr6; supply a complete chromosome VCF and set scope=whole-chromosome')
    from generate_windows import configured_manifests
    from sequence_builder import read_phenotypes
    manifest_path=resolve_path(cfg,cfg['data']['vcf_coverage'])
    meta=json.loads(manifest_path.read_text())
    if meta.get('schema_version')!=1 or meta.get('vcf_scope')!='context-windows' or meta.get('source_complete_confirmed') is not True:
        raise ValueError('coverage manifest is not a verified context-window export declaration')
    if meta.get('coordinate_system')!='0-based-half-open' or meta.get('contig')!=str(cfg['chromosome']['contig']):
        raise ValueError('coverage contig or coordinate convention differs')
    if meta.get('reference_build')!=cfg.get('project',{}).get('reference_build','OSA1/R7'):
        raise ValueError('coverage reference build differs')
    coverage=merge_intervals(meta['coverage_bed'])
    windows,_=configured_manifests(cfg)
    missing=[w['window_id'] for w in windows if not any(a<=int(w['start']) and int(w['end'])<=b for a,b in coverage)]
    if missing:
        raise ValueError(f'VCF context subset does not cover {len(missing)} required input windows; first={missing[0]}. Export a wider subset or use the full source VCF')
    samples=read_phenotypes(resolve_path(cfg,cfg['samples']['phenotype']),cfg['samples']['sample_id_column'],cfg['samples']['trait_column'])
    if set(s for s,_ in samples)-set(meta['sample_ids']):
        raise ValueError('VCF coverage manifest lacks requested cohort samples')
    if sha256_file(vcf_path)!=meta['vcf_sha256'] or sha256_file(index_path)!=meta['index_sha256']:
        raise ValueError('VCF/index SHA256 differs from coverage manifest; restore matching files or regenerate the export')
