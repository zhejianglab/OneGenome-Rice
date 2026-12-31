#!/usr/bin/env python3
"""Public Wx entry point: plan -> validate -> infer/resume -> global stats -> figures."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR / 'lib'))
from config_utils import load_config, read_tiles, resolve_path, validate_config_values, analysis_mode, analysis_intervals, bh_scope
from generate_windows import write_manifests
from validate_inputs import validate_inputs, annotation_release


def selected_gpus(value: str | None) -> list[str]:
    """CLI integers are logical indices within inherited CUDA_VISIBLE_DEVICES."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        tokens = [v.strip() for v in visible.split(',') if v.strip()]
        if not tokens or tokens == ['-1']:
            raise ValueError('CUDA_VISIBLE_DEVICES exposes no GPUs')
        if value is None:
            return tokens
        indices = [int(v.strip()) for v in value.split(',')]
        if len(indices) != len(set(indices)) or any(i < 0 or i >= len(tokens) for i in indices):
            raise ValueError('--gpus must be unique logical indices within CUDA_VISIBLE_DEVICES')
        return [tokens[i] for i in indices]
    import torch
    count = torch.cuda.device_count()
    indices = list(range(count)) if value is None else [int(v.strip()) for v in value.split(',')]
    if not indices or len(indices) != len(set(indices)) or any(i < 0 or i >= count for i in indices):
        raise ValueError('no valid CUDA GPUs selected; use --stage plan for a CPU-only configuration check')
    return [str(i) for i in indices]


def execute(script: str, args: list[str]) -> None:
    command = [sys.executable, str(SCRIPT_DIR / script)] + args
    print('$ ' + ' '.join(command), flush=True)
    subprocess.run(command, check=True)


def full_mode_config(config_path: str) -> Path:
    """Write a separate effective full config; never mutate the user's demo file."""
    cfg = load_config(config_path)
    original = Path(config_path).resolve()
    cfg.setdefault('analysis', {})['mode'] = 'full_chr6'
    for section, keys in [('data', ('vcf', 'vcf_index', 'vcf_coverage', 'fasta', 'annotation_gff', 'font', 'model')),
                          ('samples', ('phenotype',)), ('windows', ('bed', 'tiles_tsv')),
                          ('output', ('run_root',))]:
        for key in keys:
            value = cfg.get(section, {}).get(key)
            if not value:
                continue
            path = resolve_path(cfg, value).resolve()
            if section == 'windows' and path.parent.name in {'regions', 'full_chr6'}:
                path = path.parent.parent / 'full_chr6' / path.name
            if section == 'output' and path.name in {'regions', 'full_chr6'}:
                path = path.parent / 'full_chr6'
            cfg[section][key] = str(path)
    clean = {k: v for k, v in cfg.items() if not k.startswith('_')}
    target = original.parent / 'Results' / 'glutinous' / 'configs' / (original.stem + '.full_chr6.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(clean, indent=2) + '\n'
    if not target.is_file() or target.read_text() != text:
        temporary = target.with_suffix(f'.tmp.{os.getpid()}')
        temporary.write_text(text)
        os.replace(temporary, target)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(SCRIPT_DIR.parents[1] / 'wx_config.json'))
    parser.add_argument('--stage', choices=('plan', 'validate', 'run', 'merge', 'plot', 'diagnostics', 'retention'), default='run')
    parser.add_argument('--full-chr6', action='store_true', help='explicitly scan full Chr6 instead of the default Wx/ALK demo regions')
    parser.add_argument('--gpus', default=None, help='comma-separated logical GPU indices within scheduler visibility')
    parser.add_argument('--workers', type=int, default=None, help='use at most this many selected GPUs')
    parser.add_argument('--run-root', default=None, help='separate run directory; same inputs/config/code may resume')
    parser.add_argument('--tile-ids', default='', help='optional pilot tile subset; never label partial BH as chromosome-wide')
    parser.add_argument('--device', default='cuda:0', help='single-device diagnostics only')
    parser.add_argument('--start', type=int, default=1752000, help='retention window BED start')
    parser.add_argument('--sample-limit', type=int, default=None, help='retention diagnostic first N cohort members')
    args = parser.parse_args(argv)
    if args.full_chr6:
        args.config = str(full_mode_config(args.config))
    cfg = load_config(args.config)
    validate_config_values(cfg)
    root = Path(args.run_root).expanduser().resolve() if args.run_root else resolve_path(cfg, cfg['output']['run_root']).resolve()
    config = ['--config', str(Path(args.config).resolve())]
    if args.stage in ('plan', 'validate', 'run', 'merge'):
        bed, tiles_path, n_windows, n_tiles = write_manifests(args.config)
        if args.stage == 'plan':
            report = {'windows': n_windows, 'tiles': n_tiles, 'window_manifest': str(bed), 'tile_manifest': str(tiles_path),
                      'analysis_mode': analysis_mode(cfg), 'output_intervals_bed': analysis_intervals(cfg),
                      'output_positions': sum(end - start for start, end in analysis_intervals(cfg)),
                      'bh_scope': bh_scope(cfg), 'run_root': str(root),
                      'analysis_length': cfg['chromosome']['analysis_length'], 'samples': cfg['samples']['count'],
                      'parameters': cfg['attention'], 'input_readiness_checked': False,
                      'note': 'Plan only: no inputs/model/GPU read and no scientific outputs generated.'}
            print(json.dumps(report, indent=2))
            return 0
        if args.stage == 'validate':
            validate_inputs(args.config)
            print('Input and runtime-dependency checks passed; run the kernel check and a pilot before full inference.')
            return 0
    stats = root / 'chr6_stats.npz'
    if args.stage == 'diagnostics':
        validate_inputs(args.config, check_manifests=False)
        execute('representation_diagnostics.py', config + ['--device', args.device, '--output-dir', str(root / 'diagnostics'), '--plot'])
        return 0
    if args.stage == 'retention':
        validate_inputs(args.config, check_manifests=False)
        cmd = config + ['--device', args.device, '--start', str(args.start), '--output-dir', str(root / 'retention')]
        if args.sample_limit is not None:
            cmd += ['--sample-limit', str(args.sample_limit)]
        execute('retention_diagnostic.py', cmd)
        return 0
    if args.stage == 'run':
        # Validate before GPU discovery so users get concrete missing-input errors.
        validate_inputs(args.config)
        gpus = selected_gpus(args.gpus)
        if args.workers is not None:
            if args.workers <= 0 or args.workers > len(gpus):
                parser.error('--workers must be between 1 and the selected GPU count')
            gpus = gpus[:args.workers]
        cmd = config + ['--gpus', ','.join(gpus), '--run-root', str(root)]
        if args.tile_ids:
            cmd += ['--tile-ids', args.tile_ids]
        execute('chr6_pipeline.py', cmd)
        tiles = read_tiles(resolve_path(cfg, cfg['windows']['tiles_tsv']))
        missing = [t['tile_id'] for t in tiles if not (root / 'tiles' / str(t['tile_id']) / '.done').is_file()]
        if missing:
            print(f'Pilot/partial run: {len(missing)} tiles remain; no final BH or figures generated for the configured analysis scope.')
            return 0
    if args.stage in ('run', 'merge'):
        execute('merge_stats.py', config + ['--run-root', str(root)])
        execute('summarize_genes.py', config + ['--stats', str(stats)])
    if args.stage in ('run', 'merge', 'plot'):
        annotation_release(resolve_path(cfg, cfg['data']['annotation_gff']))
        if not stats.is_file():
            raise FileNotFoundError(f'complete merged statistics required: {stats}')
        summary_path = stats.with_suffix('.summary.json')
        if summary_path.is_file() and json.loads(summary_path.read_text()).get('analysis_mode', 'full_chr6') != analysis_mode(cfg):
            raise ValueError('plot mode differs from stored statistics; use --full-chr6 for full-scan results or select the regional run root')
        execute('plot_manuscript.py', config + ['--stats', str(stats), '--output-dir', str(root / 'figures'), '--bin-size', str(cfg['output'].get('display_bin_bp', 5000))])
        from provenance import file_identity
        report = {'stats': file_identity(stats), 'annotation': file_identity(resolve_path(cfg, cfg['data']['annotation_gff']), True),
                  'display_bin_bp': cfg['output'].get('display_bin_bp', 5000),
                  'analysis_mode': analysis_mode(cfg), 'bh_scope': bh_scope(cfg),
                  'display_statistic': '-log10(raw two-sided MWU P)', 'config_snapshot': {k: v for k, v in cfg.items() if not k.startswith('_')}}
        (root / 'figures' / 'plot_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
