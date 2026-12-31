#!/usr/bin/env python3
"""Merge tile statistics in coordinate order and apply global Chr6 BH FDR."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "lib"))
from config_utils import load_config, read_tiles, resolve_path, validate_config_values, analysis_intervals, analysis_mode, bh_scope  # noqa: E402

from provenance import ensure_run_manifest, check_tile_identity

DIRECTIONS = ("fwd", "rev", "sum")
FIELDS = ("group0_mean", "group1_mean", "cohen_d", "mwu_p")


def bh_finite(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg correction over finite positions only."""
    values = np.asarray(pvalues, dtype=np.float64)
    output = np.full(values.shape, np.nan, dtype=np.float64)
    finite_indices = np.flatnonzero(np.isfinite(values))
    if finite_indices.size == 0:
        return output
    finite = values[finite_indices]
    if np.any((finite < 0) | (finite > 1)):
        raise ValueError("finite P values must lie in [0, 1]")
    order = np.argsort(finite, kind="mergesort")
    ranked = finite[order]
    adjusted = ranked * finite.size / np.arange(1, finite.size + 1, dtype=np.float64)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    output[finite_indices] = restored
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(SCRIPT_DIR.parents[1] / "wx_config.json"))
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_config_values(cfg)
    analysis_length = int(cfg["chromosome"]["analysis_length"])
    run_root = Path(args.run_root).resolve()
    manifest = ensure_run_manifest(cfg, run_root)
    output = Path(args.output).resolve() if args.output else run_root / "chr6_stats.npz"
    summary_path = output.with_suffix(".summary.json")
    tiles = read_tiles(resolve_path(cfg, cfg["windows"]["tiles_tsv"]))
    intervals = analysis_intervals(cfg)
    position_count = sum(end - start for start, end in intervals)
    cursor_check = 0
    ordered_tiles = sorted(tiles, key=lambda t: int(t["core_start"]))
    for start, end in intervals:
        cursor = start
        while cursor_check < len(ordered_tiles) and int(ordered_tiles[cursor_check]["core_start"]) < end:
            tile = ordered_tiles[cursor_check]
            if int(tile["core_start"]) != cursor or not cursor < int(tile["core_end"]) <= end:
                raise ValueError("tile cores do not exactly partition configured output intervals")
            cursor = int(tile["core_end"])
            cursor_check += 1
        if cursor != end:
            raise ValueError("configured output interval is incomplete in tile manifest")
    if cursor_check != len(ordered_tiles):
        raise ValueError("unexpected tiles outside output intervals")

    missing = [str(tile["tile_id"]) for tile in tiles if not (run_root / "tiles" / str(tile["tile_id"]) / ".done").exists()]
    if missing:
        raise ValueError(f"cannot merge: {len(missing)} tiles incomplete; first={missing[0]}")
    no_stats = [str(tile["tile_id"]) for tile in tiles if not (run_root / "tiles" / str(tile["tile_id"]) / "stats.npz").exists()]
    if no_stats:
        raise ValueError(f"cannot merge: stats unavailable for {len(no_stats)} tiles; first={no_stats[0]}")

    scratch = Path(tempfile.mkdtemp(prefix="merge_stats_", dir=run_root))
    arrays: Dict[str, np.memmap] = {}
    try:
        positions = np.lib.format.open_memmap(scratch / "positions.npy", mode="w+", dtype=np.int64, shape=(position_count,))
        arrays["positions"] = positions
        for direction in DIRECTIONS:
            for field in FIELDS:
                dtype = np.float64 if field == "mwu_p" else np.float32
                arrays[f"{direction}_{field}"] = np.lib.format.open_memmap(
                    scratch / f"{direction}_{field}.npy", mode="w+", dtype=dtype, shape=(position_count,)
                )

        cursor = 0
        group_values = None
        for tile in sorted(tiles, key=lambda item: int(item["core_start"])):
            tile_dir = run_root / "tiles" / str(tile["tile_id"])
            check_tile_identity(cfg, run_root, tile)
            tile_positions = np.load(tile_dir / "positions.npy", mmap_mode="r")
            stats = np.load(tile_dir / "stats.npz")
            width = int(tile["core_end"]) - int(tile["core_start"])
            expected = np.arange(int(tile["core_start"]) + 1, int(tile["core_end"]) + 1, dtype=np.int64)
            if tile_positions.shape != (width,) or not np.array_equal(tile_positions, expected):
                raise ValueError(f"coordinate mismatch in {tile['tile_id']}")
            positions[cursor:cursor + width] = tile_positions
            for direction in DIRECTIONS:
                for field in FIELDS:
                    key = f"{direction}_{field}"
                    arrays[key][cursor:cursor + width] = stats[key]
                current_groups = stats[f"{direction}_group_values"]
                if group_values is None:
                    group_values = current_groups
                elif not np.array_equal(group_values, current_groups):
                    raise ValueError(f"phenotype group mismatch in {tile['tile_id']}")
            stats.close()
            cursor += width
        if cursor != position_count or positions[0] != intervals[0][0] + 1 or positions[-1] != intervals[-1][1]:
            raise ValueError("merged coordinates do not span configured output intervals")

        for direction in DIRECTIONS:
            arrays[f"{direction}_bh_q"] = np.lib.format.open_memmap(
                scratch / f"{direction}_bh_q.npy", mode="w+", dtype=np.float64, shape=(position_count,)
            )
            arrays[f"{direction}_bh_q"][:] = bh_finite(arrays[f"{direction}_mwu_p"])

        payload = {key: value for key, value in arrays.items()}
        payload["group_values"] = np.asarray(group_values)
        payload["analysis_mode"] = np.asarray(analysis_mode(cfg))
        payload["bh_scope"] = np.asarray(bh_scope(cfg))
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
        with temporary_output.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temporary_output, output)

        summary = {
            "run_fingerprint": manifest["fingerprint"],
            "chromosome": "Chr6",
            "contig": "6",
            "analysis_length": analysis_length,
            "analysis_mode": analysis_mode(cfg),
            "output_intervals_bed": intervals,
            "position_count": position_count,
            "positions": [int(positions[0]), int(positions[-1])],
            "tile_count": len(tiles),
            "group_values": np.asarray(group_values).tolist(),
            "bh_scope": bh_scope(cfg),
            "output": str(output),
            "finite_tests": {
                direction: int(np.isfinite(arrays[f"{direction}_mwu_p"]).sum()) for direction in DIRECTIONS
            },
        }
        temporary_summary = summary_path.with_suffix(summary_path.suffix + ".tmp")
        with temporary_summary.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_summary, summary_path)
        print(f"merged stats: {output}")
        print(f"summary: {summary_path}")
    finally:
        arrays.clear()
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
