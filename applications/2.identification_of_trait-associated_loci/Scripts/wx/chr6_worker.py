#!/usr/bin/env python3
"""Persistent one-model worker for one or more assigned Chr6 tile IDs."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "lib"))
from aggregation import (  # noqa: E402
    accumulate_sample_window,
    collapse_coordinate_means,
    finalize_means_inplace,
    normalize_token_scores,
)
from attention_kernel import AttentionExtractor  # noqa: E402
from config_utils import load_config, read_tiles, read_windows, resolve_path, validate_config_values  # noqa: E402
from sequence_builder import ConsensusSequenceBuilder  # noqa: E402
from provenance import ensure_run_manifest, check_tile_identity  # noqa: E402


def atomic_json(path: Path, data: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def direction_stats(values: np.ndarray, labels: np.ndarray, block_rows: int) -> Dict[str, np.ndarray]:
    from scipy.stats import mannwhitneyu

    groups = np.unique(labels)
    if groups.size != 2:
        raise ValueError(f"expected exactly two phenotype groups, found {groups.tolist()}")
    first = np.flatnonzero(labels == groups[0])
    second = np.flatnonzero(labels == groups[1])
    width = values.shape[1]
    mean0 = np.empty(width, dtype=np.float32)
    mean1 = np.empty(width, dtype=np.float32)
    effect = np.empty(width, dtype=np.float32)
    pvalue = np.empty(width, dtype=np.float64)
    for start in range(0, width, block_rows):
        end = min(start + block_rows, width)
        a, b = np.asarray(values[first, start:end]), np.asarray(values[second, start:end])
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore")
            mean0[start:end] = np.nanmean(a, axis=0)
            mean1[start:end] = np.nanmean(b, axis=0)
            var0 = np.nanvar(a, axis=0, ddof=1)
            var1 = np.nanvar(b, axis=0, ddof=1)
            n0 = np.sum(np.isfinite(a), axis=0)
            n1 = np.sum(np.isfinite(b), axis=0)
            pooled = np.sqrt(((n0 - 1) * var0 + (n1 - 1) * var1) / np.maximum(n0 + n1 - 2, 1))
            effect[start:end] = (mean1[start:end] - mean0[start:end]) / pooled
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pvalue[start:end] = mannwhitneyu(a, b, axis=0, alternative="two-sided", nan_policy="omit").pvalue
        except Exception:
            for column in range(end - start):
                av = a[:, column]
                bv = b[:, column]
                av, bv = av[np.isfinite(av)], bv[np.isfinite(bv)]
                pvalue[start + column] = mannwhitneyu(av, bv, alternative="two-sided").pvalue if av.size and bv.size else np.nan
    return {
        "group_values": groups,
        "group0_mean": mean0,
        "group1_mean": mean1,
        "cohen_d": effect,
        "mwu_p": pvalue,
    }


def compute_tile_stats(tile_dir: Path, labels: np.ndarray, block_rows: int) -> Tuple[bool, str | None]:
    try:
        import scipy  # noqa: F401
    except ImportError:
        return False, "scipy unavailable"
    fwd = np.load(tile_dir / "fwd.npy", mmap_mode="r")
    rev = np.load(tile_dir / "rev.npy", mmap_mode="r")
    payload: Dict[str, np.ndarray] = {}
    for direction, matrix in (("fwd", fwd), ("rev", rev)):
        stats = direction_stats(matrix, labels, block_rows)
        for name, value in stats.items():
            payload[f"{direction}_{name}"] = value
    # Sum-direction is computed in bounded coordinate blocks to avoid a second
    # tile-sized in-memory matrix.
    summed_path = tile_dir / ".sum.stats.tmp.npy"
    summed = np.lib.format.open_memmap(summed_path, mode="w+", dtype=np.float32, shape=fwd.shape)
    for start in range(0, fwd.shape[1], block_rows):
        end = min(start + block_rows, fwd.shape[1])
        summed[:, start:end] = fwd[:, start:end] + rev[:, start:end]
    stats = direction_stats(summed, labels, block_rows)
    for name, value in stats.items():
        payload[f"sum_{name}"] = value
    del summed
    summed_path.unlink(missing_ok=True)
    np.savez_compressed(tile_dir / "stats.npz", **payload)
    return True, None


def process_tile(
    tile: Dict[str, object],
    windows_by_id: Dict[str, Dict[str, object]],
    builder: ConsensusSequenceBuilder,
    extractor: AttentionExtractor,
    cfg: Dict[str, object],
    run_root: Path,
) -> None:
    tile_id = str(tile["tile_id"])
    final_dir = run_root / "tiles" / tile_id
    if (final_dir / ".done").exists():
        check_tile_identity(cfg, run_root, tile)
        print(f"{tile_id}: already complete; skipped", flush=True)
        return
    tile_parent = run_root / "tiles"
    tile_parent.mkdir(parents=True, exist_ok=True)
    # Remove partial directories left by a preempted allocation before retrying
    # this tile. Completed final directories are never touched here.
    for stale in tile_parent.glob(f".{tile_id}.tmp.*"):
        shutil.rmtree(stale, ignore_errors=True)
    temporary_dir = tile_parent / f".{tile_id}.tmp.{os.getpid()}"
    temporary_dir.mkdir(parents=True)

    core_start, core_end = int(tile["core_start"]), int(tile["core_end"])
    sample_count = len(builder.samples)
    width = core_end - core_start
    shape = (sample_count, width)
    fwd = np.lib.format.open_memmap(temporary_dir / "fwd.npy", mode="w+", dtype=np.float32, shape=shape)
    rev = np.lib.format.open_memmap(temporary_dir / "rev.npy", mode="w+", dtype=np.float32, shape=shape)
    fwd[:] = 0
    rev[:] = 0
    fwd_count_path = temporary_dir / ".fwd_count.tmp.npy"
    rev_count_path = temporary_dir / ".rev_count.tmp.npy"
    fwd_counts = np.lib.format.open_memmap(fwd_count_path, mode="w+", dtype=np.uint16, shape=shape)
    rev_counts = np.lib.format.open_memmap(rev_count_path, mode="w+", dtype=np.uint16, shape=shape)
    fwd_counts[:] = 0
    rev_counts[:] = 0

    horizon = int(cfg["attention"]["horizon"])
    include_self = bool(cfg["attention"]["include_self"])
    block_rows = int(cfg["runtime"]["block_rows"])
    batch_size = int(cfg["runtime"]["batch_size"])
    started = time.time()
    completed_windows: List[str] = []

    for window_id in tile["window_ids"]:
        window = windows_by_id[str(window_id)]
        records = builder.build_window(int(window["start"]), int(window["end"]))
        forward_sequences = [record.sequence for record in records]
        reverse_sequences = [record.reverse_sequence for record in records]
        forward_scores = extractor.score_same_length_sequences(forward_sequences, horizon, include_self, block_rows, batch_size)
        reverse_scores = extractor.score_same_length_sequences(reverse_sequences, horizon, include_self, block_rows, batch_size)
        for sample_index, record in enumerate(records):
            normalized = normalize_token_scores(forward_scores[sample_index], horizon, include_self, True)
            indices, collapsed = collapse_coordinate_means(record.positions, normalized, core_start, core_end)
            accumulate_sample_window(fwd[sample_index], fwd_counts[sample_index], indices, collapsed)

            normalized_rev = normalize_token_scores(reverse_scores[sample_index], horizon, include_self, True)
            indices, collapsed = collapse_coordinate_means(record.reverse_positions, normalized_rev, core_start, core_end)
            accumulate_sample_window(rev[sample_index], rev_counts[sample_index], indices, collapsed)
        completed_windows.append(str(window_id))
        print(f"{tile_id}: {len(completed_windows)}/{len(tile['window_ids'])} {window_id}", flush=True)

    positions = np.arange(core_start + 1, core_end + 1, dtype=np.int64)
    np.save(temporary_dir / "positions.npy", positions)
    coverage_payload: Dict[str, np.ndarray] = {
        "positions": positions,
        "fwd_mean_count": np.mean(fwd_counts, axis=0, dtype=np.float64).astype(np.float32),
        "rev_mean_count": np.mean(rev_counts, axis=0, dtype=np.float64).astype(np.float32),
        "fwd_covered_samples": np.sum(fwd_counts > 0, axis=0, dtype=np.int32),
        "rev_covered_samples": np.sum(rev_counts > 0, axis=0, dtype=np.int32),
    }
    np.savez_compressed(temporary_dir / "coverage.npz", **coverage_payload)

    for start in range(0, width, block_rows):
        end = min(start + block_rows, width)
        finalize_means_inplace(fwd[:, start:end], fwd_counts[:, start:end])
        finalize_means_inplace(rev[:, start:end], rev_counts[:, start:end])
    fwd.flush()
    rev.flush()
    del fwd, rev, fwd_counts, rev_counts
    fwd_count_path.unlink()
    rev_count_path.unlink()

    stats_written, stats_note = compute_tile_stats(temporary_dir, builder.labels, block_rows)
    metadata = {
        "tile_id": tile_id,
        "run_fingerprint": json.loads((run_root / "run_manifest.json").read_text())["fingerprint"],
        "chrom": str(tile["chrom"]),
        "core_start_bed": core_start,
        "core_end_bed": core_end,
        "output_position_start_1based": core_start + 1,
        "output_position_end_1based": core_end,
        "shape": list(shape),
        "dtype": "float32",
        "sample_ids": builder.sample_ids.tolist(),
        "labels": builder.labels.tolist(),
        "windows": completed_windows,
        "layer_index": int(cfg["attention"]["layer_index"]),
        "horizon": horizon,
        "include_self": include_self,
        "normalization": cfg["attention"]["normalization"],
        "insertion_collapse": "mean",
        "boundary_policy": cfg["tiling"]["boundary_policy"],
        "stats_written": stats_written,
        "stats_note": stats_note,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(temporary_dir / "metadata.json", metadata)
    (temporary_dir / ".done").write_text("complete\n", encoding="utf-8")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(temporary_dir, final_dir)
    print(f"{tile_id}: complete in {metadata['elapsed_seconds']:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--tile-ids", required=True, help="comma-separated tile IDs")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = load_config(args.config)
    validate_config_values(cfg)
    run_root = Path(args.run_root).resolve()
    ensure_run_manifest(cfg, run_root)
    windows = read_windows(resolve_path(cfg, cfg["windows"]["bed"]))
    tiles = read_tiles(resolve_path(cfg, cfg["windows"]["tiles_tsv"]))
    windows_by_id = {str(window["window_id"]): window for window in windows}
    tiles_by_id = {str(tile["tile_id"]): tile for tile in tiles}
    requested = [value for value in args.tile_ids.split(",") if value]
    unknown = [value for value in requested if value not in tiles_by_id]
    if unknown:
        raise ValueError(f"unknown tile IDs: {unknown}")

    model_path = resolve_path(cfg, cfg["data"]["model"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=bool(cfg["runtime"].get("local_files_only", True)))
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg["runtime"]["torch_dtype"]]
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        attn_implementation=cfg["runtime"].get("attn_implementation", "sdpa"),
        trust_remote_code=True,
        local_files_only=bool(cfg["runtime"].get("local_files_only", True)),
    ).to(torch.device(args.device))
    model.eval()
    extractor = AttentionExtractor(model, tokenizer, args.device, int(cfg["attention"]["layer_index"]))
    print(f"model loaded once; selected layer {extractor.normalized_layer}/{extractor.layer_count - 1}", flush=True)

    try:
        with ConsensusSequenceBuilder(
            resolve_path(cfg, cfg["data"]["fasta"]),
            resolve_path(cfg, cfg["data"]["vcf"]),
            resolve_path(cfg, cfg["samples"]["phenotype"]),
            str(cfg["chromosome"]["contig"]),
            str(cfg["samples"]["sample_id_column"]),
            str(cfg["samples"]["trait_column"]),
            int(cfg["samples"]["count"]),
            vcf_index_path=resolve_path(cfg, cfg["data"]["vcf_index"]) if cfg["data"].get("vcf_index") else None,
            coverage_manifest_path=resolve_path(cfg, cfg["data"]["vcf_coverage"]) if cfg["data"].get("vcf_scope") == "context-windows" else None,
        ) as builder:
            for tile_id in requested:
                process_tile(tiles_by_id[tile_id], windows_by_id, builder, extractor, cfg, run_root)
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
