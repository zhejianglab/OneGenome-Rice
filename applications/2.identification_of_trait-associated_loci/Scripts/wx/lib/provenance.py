"""Run-level provenance and strict resume guards; no silent reuse across analyses."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from config_utils import resolve_path


def file_identity(path: Path, content: bool = False) -> dict:
    path = path.resolve(strict=True)
    stat = path.stat()
    result = {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    if content:
        result['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def fingerprint(cfg: dict) -> dict:
    clean = {k: v for k, v in cfg.items() if not k.startswith('_')}
    # Location of run outputs and conda activation do not change scientific inputs.
    clean.pop('environment', None)
    clean.pop('output', None)
    files = {}
    for key in ('fasta', 'vcf', 'annotation_gff'):
        files[key] = file_identity(resolve_path(cfg, cfg['data'][key]), key == 'annotation_gff')
    if cfg['data'].get('vcf_coverage'):
        files['vcf_coverage'] = file_identity(resolve_path(cfg, cfg['data']['vcf_coverage']), True)
    files['phenotype'] = file_identity(resolve_path(cfg, cfg['samples']['phenotype']), True)
    for key in ('bed', 'tiles_tsv'):
        files[key] = file_identity(resolve_path(cfg, cfg['windows'][key]), True)
        files[key].pop('mtime_ns', None)  # regeneration of identical manifests is safe
    for key in ('fasta', 'vcf'):
        path = resolve_path(cfg, cfg['data'][key])
        suffixes = ('.fai', '.gzi') if key == 'fasta' else ('.csi', '.tbi')
        for suffix in suffixes:
            candidate = Path(str(path) + suffix)
            if candidate.is_file():
                files[key + suffix] = file_identity(candidate)
    if cfg['data'].get('vcf_index'):
        files['declared_vcf_index'] = file_identity(resolve_path(cfg, cfg['data']['vcf_index']))
    model = resolve_path(cfg, cfg['data']['model'])
    if model.is_dir():
        for path in sorted(model.iterdir()):
            if path.is_file() and path.suffix in {'.json', '.safetensors', '.bin', '.model', '.txt'}:
                files['model/' + path.name] = file_identity(path, path.suffix == '.json')
    scripts = Path(__file__).resolve().parents[1]
    code = {str(p.relative_to(scripts)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(scripts.rglob('*.py')) if 'tests' not in p.parts}
    payload = {'schema_version': 1, 'config': clean, 'inputs': files, 'code_sha256': code}
    payload['fingerprint'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload


def ensure_run_manifest(cfg: dict, run_root: Path) -> dict:
    run_root.mkdir(parents=True, exist_ok=True)
    path = run_root / 'run_manifest.json'
    current = fingerprint(cfg)
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous.get('fingerprint') != current['fingerprint']:
            raise ValueError('run fingerprint differs (configuration, inputs or code changed); choose a new --run-root instead of mixing results')
        return previous
    if any((run_root / 'tiles').glob('*/.done')):
        raise ValueError('completed tiles exist without run_manifest.json; legacy results cannot be silently resumed')
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(current, indent=2, sort_keys=True) + '\n')
    os.replace(temp, path)
    return current


def check_tile_identity(cfg: dict, run_root: Path, tile: dict) -> None:
    tile_dir = run_root / 'tiles' / str(tile['tile_id'])
    if not (tile_dir / '.done').is_file():
        raise ValueError(f"incomplete tile {tile['tile_id']}")
    manifest = run_root / 'run_manifest.json'
    if not manifest.is_file():
        raise ValueError('run_manifest.json required for completed-tile reuse')
    metadata = json.loads((tile_dir / 'metadata.json').read_text())
    run_id = json.loads(manifest.read_text())['fingerprint']
    if metadata.get('run_fingerprint') != run_id:
        raise ValueError(f"tile {tile['tile_id']} belongs to a different or unrecorded run")
    if (metadata.get('core_start_bed'), metadata.get('core_end_bed')) != (int(tile['core_start']), int(tile['core_end'])):
        raise ValueError(f"tile {tile['tile_id']} core mismatch")
    for name in ('fwd.npy', 'rev.npy', 'positions.npy', 'coverage.npz', 'stats.npz'):
        if not (tile_dir / name).is_file():
            raise ValueError(f"completed tile {tile['tile_id']} lacks {name}")
