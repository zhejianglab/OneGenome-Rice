#!/usr/bin/env python3
"""Summarize chromosome-wide position statistics over MSU gene intervals."""
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from pathlib import Path
from urllib.parse import unquote

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "lib"))
from config_utils import load_config, resolve_path, validate_config_values, analysis_mode, bh_scope  # noqa: E402


def attributes(text: str) -> dict[str, str]:
    result = {}
    for item in text.strip().split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            result[key] = unquote(value)
    return result


def read_genes(path: Path, contig: str, length: int):
    opener = gzip.open if path.suffix == ".gz" else open
    result = []
    accepted = {contig, f"Chr{contig}", f"chr{contig}"}
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[0] not in accepted or fields[2] != "gene":
                continue
            start, end = max(1, int(fields[3])), min(length, int(fields[4]))
            if end < start:
                continue
            attrs = attributes(fields[8])
            gene_id = attrs.get("Alias") or attrs.get("Name") or attrs.get("ID") or f"{fields[0]}:{start}-{end}"
            gene_id = gene_id.split(",")[0].split(".")[0]
            alias = "Wx" if gene_id == "LOC_Os06g04200" else ("ALK" if gene_id == "LOC_Os06g12450" else "")
            result.append((gene_id, alias, start, end, fields[6]))
    return result


def finite_summary(q: np.ndarray, d: np.ndarray) -> dict[str, float | int]:
    # A defined positional P/q must not disappear merely because standardized
    # effect size is undefined (e.g. zero pooled variance). Summarize separately.
    qv = np.asarray(q)[np.isfinite(q)]
    dv = np.abs(np.asarray(d)[np.isfinite(d)])
    top_n = max(1, int(np.ceil(dv.size * 0.01)))
    top = np.partition(dv, dv.size - top_n)[-top_n:] if dv.size else np.array([])
    return {
        "n_tested": int(qv.size),
        "n_finite_effect": int(dv.size),
        "min_bh_q": float(np.min(qv)) if qv.size else np.nan,
        "max_abs_d": float(np.max(dv)) if dv.size else np.nan,
        "median_abs_d": float(np.median(dv)) if dv.size else np.nan,
        "top1pct_mean_abs_d": float(np.mean(top)) if dv.size else np.nan,
        "n_bh_q_lt_0_05": int(np.sum(qv < 0.05)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(SCRIPT_DIR.parents[1] / "wx_config.json"))
    parser.add_argument("--stats", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_config_values(cfg)
    length = int(cfg["chromosome"]["analysis_length"])
    genes = read_genes(resolve_path(cfg, cfg["data"]["annotation_gff"]), str(cfg["chromosome"]["contig"]), length)
    data = np.load(Path(args.stats), allow_pickle=False)
    output = Path(args.output).resolve() if args.output else Path(args.stats).with_name("chr6_gene_summary.tsv")
    fields = ["analysis_mode", "bh_scope", "gene_id", "alias", "start_1based", "end_1based", "strand", "direction",
              "n_tested", "n_finite_effect", "min_bh_q", "max_abs_d", "median_abs_d",
              "top1pct_mean_abs_d", "n_bh_q_lt_0_05"]
    positions = data["positions"]
    rows = []
    # npz fields decompress on every indexing operation. Cache two tracks per
    # direction once, not whole-chromosome arrays again for every gene.
    for direction in ("fwd", "rev", "sum"):
        q = data[f"{direction}_bh_q"]
        d = data[f"{direction}_cohen_d"]
        for gene_id, alias, start, end, strand in genes:
            left, right = np.searchsorted(positions, [start, end + 1])
            if left == right:
                continue
            sl = slice(left, right)
            summary = finite_summary(q[sl], d[sl])
            rows.append({"analysis_mode": analysis_mode(cfg), "bh_scope": bh_scope(cfg), "gene_id": gene_id, "alias": alias, "start_1based": start,
                         "end_1based": end, "strand": strand, "direction": direction, **summary})
        del q, d
    data.close()
    # Add explicit ranks for transparent descriptive metrics within direction.
    for direction in ("fwd", "rev", "sum"):
        subset = [row for row in rows if row["direction"] == direction]
        for metric, ascending in (("min_bh_q", True), ("max_abs_d", False), ("top1pct_mean_abs_d", False)):
            def rank_key(row):
                value = float(row[metric])
                finite = np.isfinite(value)
                ordered_value = value if ascending else -value
                return (not finite, ordered_value if finite else 0.0, row["gene_id"])
            ordered = sorted(subset, key=rank_key)
            for rank, row in enumerate(ordered, 1):
                row[f"rank_{metric}"] = rank
    fields += ["rank_min_bh_q", "rank_max_abs_d", "rank_top1pct_mean_abs_d"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    print(f"genes: {len(genes)}; rows: {len(rows)}; output: {output}")


if __name__ == "__main__":
    main()
