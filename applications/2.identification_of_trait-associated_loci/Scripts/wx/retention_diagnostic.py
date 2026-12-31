#!/usr/bin/env python3
"""Measure fixed-horizon retention against full-window causal received attention.

This produces a NEW diagnostic, not a hard-coded reproduction of 91.6%.
The default excludes tokens lacking a complete horizon and reports directions
separately. Ratios are computed before uniform-null normalization/projection.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / 'lib'))
from config_utils import load_config, resolve_path, validate_config_values


def retention_fractions(band, unrestricted, horizon: int, complete_only: bool = True):
    band, full = np.asarray(band, dtype=float), np.asarray(unrestricted, dtype=float)
    if band.ndim != 1 or band.shape != full.shape or horizon < 0:
        raise ValueError('matching one-dimensional arrays and nonnegative horizon required')
    valid = np.isfinite(band) & np.isfinite(full) & (full > 0)
    if complete_only:
        valid &= np.arange(len(full)) + horizon < len(full)
    if np.any(band[valid] < -1e-7) or np.any(band[valid] > full[valid] + 1e-5):
        raise ValueError('band attention cannot exceed unrestricted received attention')
    ratio = np.full(full.shape, np.nan)
    ratio[valid] = band[valid] / full[valid]
    return ratio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(SCRIPT_DIR.parents[1] / 'wx_config.json'))
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--start', type=int, default=1752000, help='zero-based reference window start')
    parser.add_argument('--sample-limit', type=int, default=None, help='first N explicitly ordered phenotype samples')
    parser.add_argument('--directions', choices=('fwd', 'rev', 'both'), default='both')
    parser.add_argument('--include-incomplete', action='store_true', help='explicit sensitivity diagnostic including truncated terminal horizons')
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sequence_builder import ConsensusSequenceBuilder
    from attention_kernel import AttentionExtractor, fixed_horizon_causal_column_sums
    cfg = load_config(args.config)
    validate_config_values(cfg)
    width, horizon = int(cfg['windows']['length']), int(cfg['attention']['horizon'])
    from vcf_scope import require_context_coverage
    require_context_coverage(cfg, [(args.start, args.start + width)])
    if args.start < 0 or args.start + width > int(cfg['chromosome']['analysis_length']):
        raise ValueError('diagnostic window outside analysis interval')
    if args.sample_limit is not None and not 0 < args.sample_limit <= cfg['samples']['count']:
        raise ValueError('sample-limit must be between 1 and configured cohort size')
    output = Path(args.output_dir).resolve()
    if (output / 'summary.json').exists():
        raise FileExistsError('diagnostic already exists; choose a new --output-dir to avoid overwriting its provenance')
    output.mkdir(parents=True, exist_ok=True)
    model_path = resolve_path(cfg, cfg['data']['model'])
    dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[cfg['runtime']['torch_dtype']]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=cfg['runtime'].get('local_files_only', True))
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, attn_implementation=cfg['runtime'].get('attn_implementation', 'sdpa'),
                                               trust_remote_code=True, local_files_only=cfg['runtime'].get('local_files_only', True)).to(args.device).eval()
    extractor = AttentionExtractor(model, tokenizer, args.device, cfg['attention']['layer_index'])
    rows, arrays = [], {}
    directions = ('fwd', 'rev') if args.directions == 'both' else (args.directions,)
    try:
        with ConsensusSequenceBuilder(resolve_path(cfg, cfg['data']['fasta']), resolve_path(cfg, cfg['data']['vcf']),
                                      resolve_path(cfg, cfg['samples']['phenotype']), str(cfg['chromosome']['contig']),
                                      cfg['samples']['sample_id_column'], cfg['samples']['trait_column'], cfg['samples']['count'],
                                      vcf_index_path=resolve_path(cfg, cfg['data']['vcf_index']) if cfg['data'].get('vcf_index') else None,
                                      coverage_manifest_path=resolve_path(cfg, cfg['data']['vcf_coverage']) if cfg['data'].get('vcf_scope') == 'context-windows' else None) as builder:
            records = builder.build_window(args.start, args.start + width)
            records = records[:args.sample_limit] if args.sample_limit else records
            cache = {}
            for i, record in enumerate(records):
                for direction in directions:
                    sequence = record.sequence if direction == 'fwd' else record.reverse_sequence
                    key = hashlib.sha256(sequence.encode()).hexdigest()
                    if key not in cache:
                        band = extractor.score_batch([sequence], horizon, True, cfg['runtime']['block_rows'])[0]
                        q, k = extractor._apply_rope(extractor.captured['q'], extractor.captured['k'])
                        full = fixed_horizon_causal_column_sums(q, k, len(sequence) - 1, True, cfg['runtime']['block_rows'])[0].cpu().numpy()
                        cache[key] = (band, full)
                    band, full = cache[key]
                    ratio = retention_fractions(band, full, horizon, not args.include_incomplete)
                    valid = np.isfinite(ratio)
                    arrays[f'ratio_{i:04d}_{direction}'] = ratio.astype('float32')
                    rows.append({'sample_id': record.sample_id, 'direction': direction, 'tokens': len(sequence),
                                 'n_valid_tokens': int(valid.sum()),
                                 'mean_position_fraction': float(np.mean(ratio[valid])) if valid.any() else float('nan'),
                                 'ratio_of_attention_sums': float(band[valid].sum(dtype=float) / full[valid].sum(dtype=float)) if valid.any() else float('nan')})
    finally:
        extractor.close()
    fields = ['sample_id', 'direction', 'tokens', 'n_valid_tokens', 'mean_position_fraction', 'ratio_of_attention_sums']
    with (output / 'per_sample.tsv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t'); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(output / 'position_fractions.npz', **arrays)
    summary = {'reference_window_bed': [args.start, args.start + width], 'horizon_tokens': horizon, 'include_self': True,
               'complete_horizon_only': not args.include_incomplete, 'layer_index': cfg['attention']['layer_index'],
               'ratio_definition': 'raw fixed-horizon / unrestricted received attention per token, BEFORE normalization and reference projection',
               'sample_ids': [r.sample_id for r in records], 'directions': {}}
    for direction in directions:
        selected = [r for r in rows if r['direction'] == direction]
        fractions = np.concatenate([a[np.isfinite(a)] for key, a in arrays.items() if key.endswith('_' + direction)])
        summary['directions'][direction] = {'mean_of_sample_position_means': float(np.mean([r['mean_position_fraction'] for r in selected])),
                                            'pooled_token_mean_fraction': float(np.mean(fractions)),
                                            'n_valid_tokens': int(len(fractions))}
    summary['config'] = {k: v for k, v in cfg.items() if not k.startswith('_')}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['directions'], indent=2))

if __name__ == '__main__':
    main()
