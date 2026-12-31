#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mean_vs_model_pcc.py
====================
Simplified and merged from predict_xushui_by_4variety_mean.py and
summarize_results.py. Only the "shared genes + most-variable genes Top-N"
analysis pipeline is kept, producing a single summary CSV.

Pipeline:
    1. Read the gene-level input CSV (00_gene_level.csv) and filter feature_type;
    2. Pivot by feature_id into a gene x variety true_mean wide table;
    3. Shared genes: dropna across helpers + target (strict shared set);
    4. Gene "variability" = std of log1p expression across varieties, take Top-N descending;
    5. For each Top-N subset compute:
       - Mean Baseline: mean of helper varieties' true_mean;
       - OGR: the target variety's own model prediction (pred_mean);
       Two metric spaces: log1p_PCC and raw-space PCC, with dPCC = OGR - Mean Baseline;
    6. Append a final "All {N:,} shared genes" row;
    7. Write the single summary CSV with columns:
       Gene subset, Mean Baseline (log1p_PCC), OGR (log1p_PCC), Improvement (dPCC),
       Mean Baseline (PCC), OGR (PCC), Improvement (dPCC, raw)

Usage examples:
    python mean_vs_model_pcc.py \
        -i /path/to/00_gene_level.csv \
        -o mean_vs_model_pcc_summary.csv \
        -n 50 100 500

    # Custom varieties and Top-N:
    python mean_vs_model_pcc.py -i in.csv -n 20 50 100 --target Xiushui134
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

# Default input (gene-level results from the original project; override with -i)
DEFAULT_INPUT = os.path.join(
    "/mnt/rice/default/Workspace/yangdong/gene_expression_prediction",
    "answer", "metrices", "RNA-seq_CSQ2", "00_gene_level.csv",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

COLUMNS = [
    "Gene subset",
    "Mean Baseline (log1p_PCC)",
    "OGR (log1p_PCC)",
    "Improvement (ΔPCC)",
    "Mean Baseline (PCC)",
    "OGR (PCC)",
    "Improvement (ΔPCC, raw)",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Mean baseline (4 training varieties) vs model prediction PCC "
                    "comparison on the most-variable shared-gene Top-N subsets"
    )
    p.add_argument("-i", "--input", default=DEFAULT_INPUT,
                   help=f"gene-level input CSV (default: {DEFAULT_INPUT})")
    p.add_argument("-o", "--output", default=os.path.join(BASE_DIR, "mean_vs_model_pcc_summary.csv"),
                   help="single output summary CSV path (default: mean_vs_model_pcc_summary.csv "
                        "next to this script)")
    p.add_argument("-n", "--top-n", nargs="+", type=int, default=[50, 100, 500],
                   help="list of most-variable-gene Top-N values, any count, e.g.: -n 50 100 500 (default)")
    p.add_argument("--target", default="Xiushui134",
                   help="target variety (to be predicted, has model pred_mean) sample name")
    p.add_argument("--helpers", nargs="+",
                   default=["Huanghuazhan", "IAC25", "Wuyungeng", "Zhongzao35"],
                   help="training variety sample names used for the mean baseline")
    p.add_argument("--feature-type", default="gene",
                   help="feature_type to filter on (default: gene)")
    args = p.parse_args()

    if not os.path.exists(args.input):
        p.error(f"Input file not found: {args.input}")
    if args.target in args.helpers:
        p.error(f"--target ({args.target}) must not appear in --helpers")
    if any(n <= 0 for n in args.top_n):
        p.error("--top-n values must be positive integers")
    return args


# ----------------------------------------------------------------------------
# Metric functions (pure numpy, no scipy dependency)
# ----------------------------------------------------------------------------
def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2:
        return np.nan
    sx = x - x.mean()
    sy = y - y.mean()
    denom = np.sqrt((sx ** 2).sum() * (sy ** 2).sum())
    if denom == 0:
        return np.nan
    return float((sx * sy).sum() / denom)


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    if ss_tot == 0:
        return np.nan
    return float(1.0 - ss_res / ss_tot)


def summarize(y_true, y_pred):
    """pcc / r2 metrics in both log1p space and raw space."""
    yt_log = np.log1p(y_true)
    yp_log = np.log1p(y_pred)
    return {
        "log1p_pcc": pearson(yp_log, yt_log),
        "log1p_r2": r2_score(yt_log, yp_log),
        "raw_pcc": pearson(y_pred, y_true),
        "raw_r2": r2_score(y_true, y_pred),
    }


def fmt(x):
    """Format a number: NaN -> '—', otherwise 4 decimal places."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.4f}"


def fmt_signed(x):
    """Format a signed number (for Improvement columns): NaN -> '—',
    otherwise '+0.3921' / '-0.0192'."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.4f}"


def delta(a, b):
    """a - b; NaN if either input is NaN."""
    if a is None or b is None or (isinstance(a, float) and np.isnan(a)) or \
            (isinstance(b, float) and np.isnan(b)):
        return np.nan
    return a - b


def format_pcc_row(subset, base_m, ogr_m):
    """Build one summary row (Mean Baseline / OGR / dPCC), in log1p and raw spaces."""
    return {
        "Gene subset": subset,
        "Mean Baseline (log1p_PCC)": fmt(base_m["log1p_pcc"]),
        "OGR (log1p_PCC)": fmt(ogr_m["log1p_pcc"]),
        "Improvement (ΔPCC)": fmt_signed(delta(ogr_m["log1p_pcc"], base_m["log1p_pcc"])),
        "Mean Baseline (PCC)": fmt(base_m["raw_pcc"]),
        "OGR (PCC)": fmt(ogr_m["raw_pcc"]),
        "Improvement (ΔPCC, raw)": fmt_signed(delta(ogr_m["raw_pcc"], base_m["raw_pcc"])),
    }


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def main():
    args = parse_args()

    print(f"[1/4] Reading data: {args.input}")
    df = pd.read_csv(args.input)
    gene = df[df["feature_type"] == args.feature_type].copy()
    print(f"      {args.feature_type}-level records: {len(gene)}")
    print(f"      Varieties: {sorted(gene['sample'].unique())}")

    varieties = list(args.helpers) + [args.target]

    # Gene x variety true_mean wide table
    pivot = gene.pivot_table(
        index="feature_id", columns="sample", values="true_mean", aggfunc="first"
    )
    missing = [v for v in varieties if v not in pivot.columns]
    if missing:
        sys.exit(f"❌ Input data is missing variety columns: {missing}")
    pivot = pivot[varieties]
    print(f"      Genes in wide table: {len(pivot)}")

    # ---- Shared genes: strict dropna ----
    common = pivot.dropna(subset=varieties)
    n_common = len(common)
    print(f"[2/4] Shared genes (valid in all {len(varieties)} varieties): {n_common}")
    if n_common < 2:
        sys.exit("❌ Fewer than 2 shared genes; cannot compute metrics")

    # ---- Gene variability: std of log1p expression across varieties ----
    variability = np.log1p(common[varieties]).std(axis=1, ddof=0)

    # ---- Align the target model prediction (pred_mean) to the shared set ----
    target_pred = (
        gene[gene["sample"] == args.target]
        .drop_duplicates("feature_id")
        .set_index("feature_id")["pred_mean"]
        .reindex(common.index)
    )
    n_pred_na = int(target_pred.isna().sum())
    if n_pred_na:
        print(f"      Warning: {args.target} model prediction missing for {n_pred_na} shared "
              f"genes; they are dropped from the shared set")
        keep = target_pred.notna().to_numpy()
        common = common.loc[keep]
        variability = variability.loc[keep]
        target_pred = target_pred.loc[keep]
        n_common = len(common)
        print(f"      Shared genes after dropping: {n_common}")

    helper_mean = common[args.helpers].mean(axis=1)

    # ---- Top-N most variable genes + all shared genes ----
    print("[3/4] Computing Top-N most-variable-gene metrics ...")
    rows = []
    for top_n in sorted(set(args.top_n)):
        if top_n > n_common:
            print(f"      Warning: Top {top_n} exceeds the shared gene count {n_common}; "
                  f"truncated to {n_common}")
            top_n = n_common
        mask = variability.nlargest(top_n).index
        y = common.loc[mask, args.target].to_numpy()
        p4 = helper_mean.loc[mask].to_numpy()
        pm = target_pred.loc[mask].to_numpy()
        base = summarize(y, p4)
        ogr = summarize(y, pm)
        rows.append(format_pcc_row(f"Top {top_n} most variable genes", base, ogr))
        print(
            f"      Top {top_n:>6}: baseline log1p_PCC={base['log1p_pcc']:.4f} | "
            f"model log1p_PCC={ogr['log1p_pcc']:.4f} | Δ={ogr['log1p_pcc'] - base['log1p_pcc']:+.4f}"
        )

    y_all = common[args.target].to_numpy()
    p4_all = helper_mean.to_numpy()
    pm_all = target_pred.to_numpy()
    rows.append(format_pcc_row(
        f"All {n_common:,} shared genes",
        summarize(y_all, p4_all),
        summarize(y_all, pm_all),
    ))

    table = pd.DataFrame(rows, columns=COLUMNS)

    # ---- Save the single output ----
    print("[4/4] Saving results ...")
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(args.output, index=False)

    print()
    print(table.to_string(index=False))
    print()
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
