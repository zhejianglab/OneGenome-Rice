#!/usr/bin/env python3
"""Generate stable 32 kb windows and disjoint 512 kb tile cores."""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "lib"))
from config_utils import comma_join, load_config, resolve_path, validate_config_values, analysis_intervals, analysis_mode  # noqa: E402


def window_starts(analysis_length: int, window_length: int, stride: int) -> List[int]:
    if not (0 < window_length <= analysis_length and stride > 0):
        raise ValueError("invalid analysis/window/stride lengths")
    starts = list(range(0, analysis_length - window_length + 1, stride))
    terminal = analysis_length - window_length
    if terminal not in starts:
        starts.append(terminal)
    return sorted(set(starts))


def make_windows(chrom: str, analysis_length: int, window_length: int, stride: int) -> List[Dict[str, object]]:
    result = []
    for start in window_starts(analysis_length, window_length, stride):
        result.append({
            "chrom": chrom,
            "start": start,
            "end": start + window_length,
            "window_id": f"chr6_w{start:08d}_{start + window_length:08d}",
        })
    return result


def intersects(a0: int, a1: int, b0: int, b1: int) -> bool:
    return a0 < b1 and b0 < a1


def make_tiles(
    chrom: str,
    analysis_length: int,
    tile_size: int,
    horizon: int,
    windows: List[Dict[str, object]],
    order: str = "coordinate",
    anchor_position_1based: int | None = None,
) -> List[Dict[str, object]]:
    tiles: List[Dict[str, object]] = []
    for index, core_start in enumerate(range(0, analysis_length, tile_size)):
        core_end = min(core_start + tile_size, analysis_length)
        fwd = []
        rev = []
        union = []
        for window in windows:
            start, end = int(window["start"]), int(window["end"])
            window_id = str(window["window_id"])
            # BED-space valid reference ranges for a length-W invariant sequence.
            # Actual indel-aware validity is re-evaluated by token index in the worker.
            if intersects(start, end - horizon, core_start, core_end):
                fwd.append(window_id)
            if intersects(start + horizon, end, core_start, core_end):
                rev.append(window_id)
            # The worker re-evaluates validity in token space after applying
            # indels. Use every full window intersecting the tile core as the
            # conservative execution union so small insertion-induced token
            # shifts cannot omit a boundary contribution.
            if intersects(start, end, core_start, core_end):
                union.append(window_id)
        tiles.append({
            "tile_id": f"tile_{index:04d}",
            "chrom": chrom,
            "core_start": core_start,
            "core_end": core_end,
            "fwd_window_ids": fwd,
            "rev_window_ids": rev,
            "window_ids": union,
        })
    if order == "coordinate":
        return tiles
    if order != "wx_outward" or anchor_position_1based is None:
        raise ValueError("wx_outward tile order requires anchor_position_1based")
    anchor_bed = anchor_position_1based - 1
    center_index = next(
        index for index, tile in enumerate(tiles)
        if int(tile["core_start"]) <= anchor_bed < int(tile["core_end"])
    )
    priority_indices = [center_index]
    distance = 1
    while len(priority_indices) < len(tiles):
        left, right = center_index - distance, center_index + distance
        if left >= 0:
            priority_indices.append(left)
        if right < len(tiles):
            priority_indices.append(right)
        distance += 1
    ordered = [tiles[index] for index in priority_indices]
    for priority, tile in enumerate(ordered):
        tile["priority"] = priority
        tile["distance_from_anchor_tiles"] = abs(priority_indices[priority] - center_index)
    return ordered


def configured_manifests(cfg: dict) -> tuple[list[dict], list[dict]]:
    chrom = str(cfg["chromosome"]["contig"])
    analysis_length = int(cfg["chromosome"]["analysis_length"])
    windows = make_windows(chrom, analysis_length, int(cfg["windows"]["length"]), int(cfg["windows"]["stride"]))
    tiles = make_tiles(
        chrom,
        analysis_length,
        int(cfg["tiling"]["tile_size"]),
        int(cfg["attention"]["horizon"]),
        windows,
        str(cfg["tiling"].get("order", "coordinate")),
        int(cfg["tiling"]["anchor_position_1based"])
        if cfg["tiling"].get("anchor_position_1based") is not None else None,
    )

    if analysis_mode(cfg) == "regions":
        selected = []
        for region_number, (start, end) in enumerate(analysis_intervals(cfg)):
            for tile in tiles:
                left, right = max(start, int(tile["core_start"])), min(end, int(tile["core_end"]))
                if left >= right:
                    continue
                item = dict(tile)
                item.update(tile_id=f"region{region_number + 1}_{tile['tile_id']}", core_start=left, core_end=right)
                item["window_ids"] = [w["window_id"] for w in windows if intersects(int(w["start"]), int(w["end"]), left, right)]
                item["fwd_window_ids"] = [w["window_id"] for w in windows if intersects(int(w["start"]), int(w["end"]) - int(cfg["attention"]["horizon"]), left, right)]
                item["rev_window_ids"] = [w["window_id"] for w in windows if intersects(int(w["start"]) + int(cfg["attention"]["horizon"]), int(w["end"]), left, right)]
                selected.append(item)
        tiles = selected
        used = {wid for t in tiles for wid in t["window_ids"]}
        windows = [w for w in windows if w["window_id"] in used]
    return windows, tiles


def write_manifests(config_path: str | Path) -> tuple[Path, Path, int, int]:
    cfg = load_config(config_path)
    validate_config_values(cfg)
    windows, tiles = configured_manifests(cfg)

    bed_path = resolve_path(cfg, cfg["windows"]["bed"])
    tiles_path = resolve_path(cfg, cfg["windows"]["tiles_tsv"])
    bed_path.parent.mkdir(parents=True, exist_ok=True)
    tiles_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_bed = bed_path.with_name(f".{bed_path.name}.tmp.{os.getpid()}")
    temporary_tiles = tiles_path.with_name(f".{tiles_path.name}.tmp.{os.getpid()}")
    with temporary_bed.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for row in windows:
            writer.writerow([row["chrom"], row["start"], row["end"], row["window_id"]])

    with temporary_tiles.open("w", encoding="utf-8", newline="") as handle:
        fields = ["tile_id", "chrom", "core_start", "core_end", "fwd_window_ids", "rev_window_ids", "window_ids"]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for tile in tiles:
            writer.writerow({
                "tile_id": tile["tile_id"],
                "chrom": tile["chrom"],
                "core_start": tile["core_start"],
                "core_end": tile["core_end"],
                "fwd_window_ids": comma_join(tile["fwd_window_ids"]),
                "rev_window_ids": comma_join(tile["rev_window_ids"]),
                "window_ids": comma_join(tile["window_ids"]),
            })
    for temporary, target in ((temporary_bed, bed_path), (temporary_tiles, tiles_path)):
        if target.is_file() and target.read_bytes() == temporary.read_bytes():
            temporary.unlink()
        else:
            os.replace(temporary, target)
    return bed_path, tiles_path, len(windows), len(tiles)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(SCRIPT_DIR.parents[1] / "wx_config.json"))
    args = parser.parse_args()
    bed, tiles, n_windows, n_tiles = write_manifests(args.config)
    print(f"wrote {n_windows} windows: {bed}")
    print(f"wrote {n_tiles} tiles: {tiles}")


if __name__ == "__main__":
    main()
