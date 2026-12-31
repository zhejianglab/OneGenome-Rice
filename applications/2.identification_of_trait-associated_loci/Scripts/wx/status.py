#!/usr/bin/env python3
"""Report tile completion, validation failures, and an empirical ETA."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "lib"))
from config_utils import load_config, read_tiles, resolve_path  # noqa: E402


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if days: parts.append(f"{days}d")
    if days or hours: parts.append(f"{hours}h")
    if days or hours or minutes: parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(SCRIPT_DIR.parents[1] / "wx_config.json"))
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tiles = read_tiles(resolve_path(cfg, cfg["windows"]["tiles_tsv"]))
    run_root = Path(args.run_root).resolve()
    complete, incomplete, invalid = [], [], []
    elapsed_per_window = []
    for tile in tiles:
        tile_id = str(tile["tile_id"])
        directory = run_root / "tiles" / tile_id
        if not (directory / ".done").exists():
            incomplete.append(tile_id)
            continue
        required = ["fwd.npy", "rev.npy", "positions.npy", "coverage.npz", "metadata.json", "stats.npz"]
        missing = [name for name in required if not (directory / name).exists()]
        if missing:
            invalid.append({"tile_id": tile_id, "missing": missing})
            continue
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        window_count = max(1, len(metadata.get("windows", [])))
        elapsed = float(metadata.get("elapsed_seconds", 0.0))
        if elapsed > 0:
            elapsed_per_window.append(elapsed / window_count)
        complete.append(tile_id)
    median = statistics.median(elapsed_per_window) if elapsed_per_window else None
    remaining_windows = sum(len(tile["window_ids"]) for tile in tiles if str(tile["tile_id"]) in set(incomplete))
    plan_path = run_root / "pipeline_plan.json"
    active_workers = 1
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        active_workers = max(1, sum(bool(items) for items in plan.get("assignments", {}).values()))
    eta = remaining_windows * median / active_workers if median is not None else None
    result = {
        "run_root": str(run_root), "total_tiles": len(tiles),
        "complete_tiles": len(complete), "incomplete_tiles": len(incomplete),
        "invalid_complete_tiles": invalid,
        "first_incomplete": incomplete[:20],
        "median_seconds_per_tile_window": median,
        "active_worker_queues": active_workers,
        "remaining_tile_window_jobs": remaining_windows,
        "estimated_remaining": format_seconds(eta) if eta is not None else "unavailable until a tile completes",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if invalid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
