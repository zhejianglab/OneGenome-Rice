#!/usr/bin/env python3
"""Coordinate persistent one-model-per-GPU workers and strictly validate resume."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / 'lib'))
from config_utils import load_config, read_tiles, resolve_path, validate_config_values
from provenance import ensure_run_manifest, check_tile_identity
from validate_inputs import validate_inputs


def parse_gpus(value: str) -> list[str]:
    gpus = [item.strip() for item in value.split(',')]
    if not gpus or any(not g for g in gpus) or len(gpus) != len(set(gpus)):
        raise ValueError('GPU IDs must be nonempty and unique')
    if any(not all(c.isalnum() or c in '-_./' for c in g) for g in gpus):
        raise ValueError('invalid GPU ID')
    return gpus


def coordinate(args) -> None:
    cfg = load_config(args.config)
    validate_config_values(cfg)
    validate_inputs(args.config, require_runtime_dependencies=not args.dry_run)
    gpus = parse_gpus(args.gpus)
    root = Path(args.run_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / 'tiles').mkdir(exist_ok=True)
    if not args.dry_run:
        ensure_run_manifest(cfg, root)
    tiles = read_tiles(resolve_path(cfg, cfg['windows']['tiles_tsv']))
    requested = [t.strip() for t in args.tile_ids.split(',') if t.strip()]
    known = {str(t['tile_id']) for t in tiles}
    if len(requested) != len(set(requested)) or set(requested) - known:
        raise ValueError('duplicate or unknown tile IDs')
    if requested:
        tiles = [t for t in tiles if str(t['tile_id']) in set(requested)]
    for tile in tiles:
        if (root / 'tiles' / str(tile['tile_id']) / '.done').is_file():
            check_tile_identity(cfg, root, tile)
    pending = [t for t in tiles if not (root / 'tiles' / str(t['tile_id']) / '.done').is_file()]
    assignments = {gpu: [] for gpu in gpus}
    for i, tile in enumerate(pending):
        assignments[gpus[i % len(gpus)]].append(str(tile['tile_id']))
    plan = {'requested_tiles': len(tiles), 'already_done': len(tiles) - len(pending),
            'pending': len(pending), 'assignments': assignments, 'run_root': str(root)}
    (root / 'pipeline_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run or not pending:
        return
    processes = []
    try:
        for gpu, ids in assignments.items():
            if not ids:
                continue
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = gpu
            safe_gpu = gpu.replace('/', '_')
            logfile = root / f'worker_gpu_{safe_gpu}.log'
            handle = logfile.open('a')
            command = [sys.executable, str(SCRIPT_DIR / 'chr6_worker.py'), '--config',
                       str(Path(args.config).resolve()), '--run-root', str(root),
                       '--tile-ids', ','.join(ids), '--device', 'cuda:0']
            try:
                process = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
            except BaseException:
                handle.close()
                raise
            processes.append((gpu, process, handle, logfile))
        while any(p.poll() is None for _, p, _, _ in processes):
            failed = [(g, p.returncode, f) for g, p, _, f in processes if p.poll() not in (None, 0)]
            if failed:
                for _, _, logfile in failed:
                    print(f'--- {logfile}: last 18 lines ---\n' + '\n'.join(logfile.read_text(errors="replace").splitlines()[-18:]), file=sys.stderr, flush=True)
                raise RuntimeError(f'worker failure(s): {failed}')
            time.sleep(1)
        failed = [(g, p.returncode, f) for g, p, _, f in processes if p.returncode]
        if failed:
            for _, _, logfile in failed:
                print(f'--- {logfile}: last 18 lines ---\n' + '\n'.join(logfile.read_text(errors="replace").splitlines()[-18:]), file=sys.stderr, flush=True)
            raise RuntimeError(f'worker failure(s): {failed}')
    finally:
        for _, process, _, _ in processes:
            if process.poll() is None:
                process.terminate()
        for _, process, handle, _ in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            handle.close()
    print('all assigned tiles completed', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(SCRIPT_DIR.parents[1] / 'wx_config.json'))
    parser.add_argument('--gpus', required=True, help='physical IDs or scheduler visibility tokens; public wrapper maps logical IDs')
    parser.add_argument('--run-root', required=True)
    parser.add_argument('--tile-ids', default='')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = Path(args.run_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.coordinator.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('another coordinator is using this run root') from exc
        coordinate(args)

if __name__ == '__main__':
    main()
