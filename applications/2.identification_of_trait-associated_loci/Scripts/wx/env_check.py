#!/usr/bin/env python3
"""Check the public Wx configuration; optional explicit reference preparation."""
from __future__ import annotations
import argparse
import gzip
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / 'lib'))
from config_utils import load_config, resolve_path, validate_config_values
from validate_inputs import validate_inputs


def prepare_reference(source: Path, target: Path) -> None:
    """Create a NEW indexed BGZF FASTA, normalizing Chr6/chr6 names to 6."""
    import pysam
    if target.exists() or any(Path(str(target) + s).exists() for s in ('.fai', '.gzi')):
        raise FileExistsError(f'refusing to overwrite reference or indexes: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + f'.tmp.{os.getpid()}.gz')
    opener = gzip.open if source.suffix in {'.gz', '.bgz'} else open
    names = set()
    try:
        with opener(source, 'rt') as inp, pysam.BGZFile(str(temp), 'wb') as out:
            for line in inp:
                if line.startswith('>'):
                    fields = line[1:].strip().split(maxsplit=1)
                    name = fields[0]
                    name = name[3:] if name.lower().startswith('chr') else name
                    if name in names:
                        raise ValueError(f'contig-name normalization creates duplicate {name}')
                    names.add(name)
                    line = '>' + name + (' ' + fields[1] if len(fields) > 1 else '') + '\n'
                out.write(line.encode())
        if not names:
            raise ValueError('reference has no FASTA records')
        pysam.faidx(str(temp))
        for suffix in ('', '.fai', '.gzi'):
            os.replace(Path(str(temp) + suffix), Path(str(target) + suffix))
    finally:
        for suffix in ('', '.fai', '.gzi'):
            Path(str(temp) + suffix).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(SCRIPT_DIR.parents[1] / 'wx_config.json'))
    parser.add_argument('--download-reference', action='store_true')
    parser.add_argument('--reference-source', type=Path, help='create configured FASTA from a local plain/gzip FASTA without overwriting either source or existing target')
    parser.add_argument('--skip-model', action='store_true')
    parser.add_argument('--no-runtime-dependency-check', action='store_true')
    args = parser.parse_args()
    cfg = load_config(args.config)
    validate_config_values(cfg)
    if args.download_reference and args.reference_source:
        parser.error('choose download or local reference source, not both')
    target = resolve_path(cfg, cfg['data']['fasta'])
    if args.reference_source:
        prepare_reference(args.reference_source, target)
    if args.download_reference:
        url = cfg.get('reference_download_url', 'https://rice.uga.edu/osa1r7_download/osa1_r7.asm.fa.gz')
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'reference.fa.gz'
            print(f'Downloading {url}', flush=True)
            urllib.request.urlretrieve(url, source)
            prepare_reference(source, target)
    validate_inputs(args.config, not args.no_runtime_dependency_check, not args.skip_model, check_manifests=False)
    print('Wx input checks passed. Verify the checkpoint kernel and a pilot before full inference.')

if __name__ == '__main__':
    main()
