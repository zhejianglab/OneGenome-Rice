#!/usr/bin/env python3
"""双阈值双类分组血缘渗入分析：滑动窗 top-k 聚合 + overlap 区域融合 + 全基因组图谱。"""
from __future__ import annotations

import argparse
import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

CHROMOSOMES = [f"Chr{i:02d}" for i in range(1, 13)]
PLOT_X_MODE = "center"
JAP_COLOR = "#4874cb"
IND_COLOR = "#dc6b2d"
UNCERTAIN_COLOR = "#9e9e9e"
PROB_JAP_COLOR = JAP_COLOR
PROB_IND_COLOR = IND_COLOR
GROUP_IND = "Ind"
GROUP_JAP = "Jap"
GROUP_UNCERTAIN = "uncertain"
GROUP_ORDER = (GROUP_IND, GROUP_JAP, GROUP_UNCERTAIN)
GROUP_STYLES = {
    GROUP_IND: {"color": IND_COLOR, "label": "Ind"},
    GROUP_JAP: {"color": JAP_COLOR, "label": "Jap"},
    GROUP_UNCERTAIN: {"color": UNCERTAIN_COLOR, "label": "uncertain"},
}
GROUP_SCORE_COLS = {
    GROUP_IND: {"mean_score": "topk_mean_ind"},
    GROUP_JAP: {"mean_score": "topk_mean_jap"},
    GROUP_UNCERTAIN: {"mean_jap": "topk_mean_jap", "mean_ind": "topk_mean_ind"},
}
DEFAULT_ANNOTATION_GFF = "data_root/annotation_data/chalk5.yf47.gff"
ANNOTATION_FEATURES = ("gene",)
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class DualConfig:
    thresholds: dict[str, float]
    prob_cols: dict[str, str]


def parse_threshold_list(raw: str) -> list[float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if len(values) != 2:
        raise ValueError(f"threshold must be [thr_jap, thr_ind], got {raw!r}")
    return values


def build_dual_config(threshold_raw: str, columns: list[str]) -> DualConfig:
    threshold_values = parse_threshold_list(threshold_raw)
    return DualConfig(
        thresholds={"jap": threshold_values[0], "ind": threshold_values[1]},
        prob_cols=resolve_prob_columns(columns),
    )


def load_analysis_config(config_path: str) -> dict:
    """读取 analysis 窗口参数；分组阈值复用 integrate.thresholds [thr_jap, thr_ind]。"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    integrate = config.get("integrate") or {}
    analysis = config.get("analysis") or {}
    if "thresholds" not in integrate:
        raise ValueError("config.integrate.thresholds is required")
    thresholds = integrate["thresholds"]
    if not isinstance(thresholds, (list, tuple)) or len(thresholds) != 2:
        raise ValueError(
            "config.integrate.thresholds must be a list of exactly 2 values [thr_jap, thr_ind]"
        )

    required_keys = ("window_size", "window_step", "segment_size", "top_k")
    missing = [key for key in required_keys if key not in analysis]
    if missing:
        raise ValueError(f"config.analysis missing keys: {missing}")

    thr = [float(x) for x in thresholds]
    return {
        "threshold": f"{thr[0]},{thr[1]}",
        "window_size": int(analysis["window_size"]),
        "window_step": int(analysis["window_step"]),
        "segment_size": int(analysis["segment_size"]),
        "top_k": int(analysis["top_k"]),
    }


def resolve_prob_columns(columns: list[str]) -> dict[str, str]:
    col_set = set(columns)
    if {"prob_jap", "prob_ind"}.issubset(col_set):
        return {"jap": "prob_jap", "ind": "prob_ind"}
    if {"prob_0", "prob_1"}.issubset(col_set):
        return {"jap": "prob_0", "ind": "prob_1"}
    raise ValueError("input TSV must contain prob_jap/prob_ind or prob_0/prob_1")


def assign_dual_group(
    topk_mean_jap: float,
    topk_mean_ind: float,
    threshold_jap: float,
    threshold_ind: float,
) -> str:
    if topk_mean_jap >= threshold_jap and topk_mean_ind < threshold_ind:
        return GROUP_JAP
    if topk_mean_jap < threshold_jap and topk_mean_ind >= threshold_ind:
        return GROUP_IND
    return GROUP_UNCERTAIN


def threshold_rule_text(config: DualConfig) -> str:
    t_jap = config.thresholds["jap"]
    t_ind = config.thresholds["ind"]
    return (
        f"Ind: prob_jap < {t_jap} & prob_ind >= {t_ind}; "
        f"Jap: prob_jap >= {t_jap} & prob_ind < {t_ind}; "
        f"uncertain: otherwise"
    )


def normalize_chr_name(text: str) -> str:
    raw = str(text).strip()
    match = re.match(r"(?i)^chr0*(\d+)$", raw)
    if match:
        n = int(match.group(1))
        if 1 <= n <= 12:
            return f"Chr{n:02d}"
    return raw


def parse_chrom_id(chrom: str) -> str:
    text = str(chrom)
    match = re.search(r"OriSeqID=([^\t\s]+)", text)
    if match:
        return normalize_chr_name(match.group(1))
    chr_match = re.search(r"(?i)(?:^|[\s\t])(Chr0*\d+)(?:_|$)", text)
    if chr_match:
        return normalize_chr_name(chr_match.group(1))
    first = text.split()[0] if text.split() else text
    normalized = normalize_chr_name(first)
    if normalized != first:
        return normalized
    num_match = re.search(r"(\d+)$", first)
    if num_match:
        n = int(num_match.group(1))
        if 1 <= n <= 12:
            return f"Chr{n:02d}"
    return text


def resolve_repo_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_file() or path.is_absolute():
        return path
    candidate = REPO_ROOT / path
    return candidate if candidate.exists() else path


def parse_gff_gene_label(attributes: str) -> str:
    for part in attributes.split(";"):
        if "Gene Symbol" in part and "=" in part:
            label = part.split("=", 1)[1]
            label = label.replace("%2C", ",").split(",")[0].strip()
            if label:
                return label
    name_match = re.search(r"Name=([^;]+)", attributes)
    if name_match:
        return name_match.group(1)
    id_match = re.search(r"ID=([^;]+)", attributes)
    return id_match.group(1) if id_match else "gene"


def build_seqid_to_chr_map(
    chrom_values: pd.Series | None = None,
    chr_names: dict[str, str] | None = None,
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for chr_id, seqid in (chr_names or {}).items():
        if seqid:
            mapping[str(seqid)] = str(chr_id)
    if chrom_values is not None:
        for chrom in chrom_values.dropna().unique():
            text = str(chrom)
            seqid = text.split()[0].split("\t")[0]
            chr_id = parse_chrom_id(text)
            if chr_id in CHROMOSOMES:
                mapping[seqid] = chr_id
    return mapping


def load_gene_annotations(
    gff_path: Path,
    seqid_to_chr: dict[str, str],
    feature_types: tuple[str, ...] = ANNOTATION_FEATURES,
    chromosomes: list[str] | None = None,
) -> pd.DataFrame:
    rows = []
    allowed_chroms = set(chromosomes or [])
    with gff_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            seqid, feature = parts[0], parts[2]
            if feature not in feature_types:
                continue
            chr_id = seqid_to_chr.get(seqid)
            if not chr_id:
                continue
            if allowed_chroms and chr_id not in allowed_chroms:
                continue
            rows.append(
                {
                    "chr_id": chr_id,
                    "start": int(parts[3]) - 1,
                    "end": int(parts[4]),
                    "label": parse_gff_gene_label(parts[8]),
                    "feature": feature,
                    "seqid": seqid,
                }
            )
    return pd.DataFrame(rows)


def prepare_segments(df: pd.DataFrame, chromosomes: list[str], prob_cols: list[str]) -> pd.DataFrame:
    for col in prob_cols:
        if col not in df.columns:
            raise ValueError(f"Missing probability column: {col}")
    out = df.copy()
    out["chr_id"] = out["chrom"].map(parse_chrom_id)
    out = out[out["chr_id"].isin(chromosomes)].copy()
    if out.empty:
        raise ValueError("No records found for Chr01-Chr12")
    return out.sort_values(["chr_id", "start"]).reset_index(drop=True)


def aggregate_windows(
    chr_df: pd.DataFrame,
    prob_cols: list[str],
    window_size: int,
    window_step: int,
    segment_size: int,
    top_k: int,
    min_segments: int,
) -> pd.DataFrame:
    prob_arrays = {col: chr_df[col].to_numpy(dtype=float) for col in prob_cols}
    starts = chr_df["start"].to_numpy(dtype=int)
    n_segments = len(starts)
    window_segments = window_size // segment_size
    step_segments = window_step // segment_size
    score_columns = [f"topk_mean_{col.replace('prob_', '')}" for col in prob_cols]
    empty_columns = ["chr_id", "win_start", "win_end", "center", "n_segments"] + score_columns

    if n_segments < min_segments:
        return pd.DataFrame(columns=empty_columns)

    if n_segments < window_segments:
        window_indices = np.array([0], dtype=int)
    else:
        last_start_idx = n_segments - window_segments
        window_indices = np.arange(0, last_start_idx + 1, step_segments, dtype=int)

    rows = []
    for idx in window_indices:
        n_in_window = min(len(prob_arrays[prob_cols[0]]) - idx, window_segments)
        if n_in_window < min_segments:
            continue
        k = min(top_k, n_in_window)
        win_start = int(starts[idx])
        win_end = win_start + window_size
        row = {
            "chr_id": chr_df["chr_id"].iloc[0],
            "win_start": win_start,
            "win_end": win_end,
            "center": win_start + window_size // 2,
            "n_segments": n_in_window,
        }
        for col in prob_cols:
            segment_slice = prob_arrays[col][idx : idx + window_segments]
            row[f"topk_mean_{col.replace('prob_', '')}"] = float(np.sort(segment_slice)[-k:].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_all_windows(
    segments_df: pd.DataFrame,
    prob_cols: list[str],
    window_size: int,
    window_step: int,
    segment_size: int,
    top_k: int,
    min_segments: int,
) -> pd.DataFrame:
    windows = []
    for _, chr_df in segments_df.groupby("chr_id", sort=False):
        chr_windows = aggregate_windows(
            chr_df,
            prob_cols=prob_cols,
            window_size=window_size,
            window_step=window_step,
            segment_size=segment_size,
            top_k=top_k,
            min_segments=min_segments,
        )
        if not chr_windows.empty:
            windows.append(chr_windows)
    if not windows:
        raise ValueError("No sliding windows were generated")
    return pd.concat(windows, ignore_index=True)


def mark_window_groups(windows_df: pd.DataFrame, config: DualConfig) -> pd.DataFrame:
    windows_df = windows_df.copy()
    windows_df["group"] = windows_df.apply(
        lambda row: assign_dual_group(
            row["topk_mean_jap"],
            row["topk_mean_ind"],
            config.thresholds["jap"],
            config.thresholds["ind"],
        ),
        axis=1,
    )
    return windows_df


def call_regions(windows_df: pd.DataFrame, mask: pd.Series, score_cols: dict[str, str]) -> pd.DataFrame:
    selected = windows_df[mask].copy()
    mean_names = list(score_cols.keys())
    empty_cols = ["chr_id", "start", "end", *mean_names, "n_windows"]
    if selected.empty:
        return pd.DataFrame(columns=empty_cols)

    selected = selected.sort_values(["chr_id", "win_start"]).reset_index(drop=True)
    regions = []
    for chr_id, chr_selected in selected.groupby("chr_id", sort=False):
        current = None
        for row in chr_selected.itertuples(index=False):
            scores = {out_name: getattr(row, win_col) for out_name, win_col in score_cols.items()}
            if current is None:
                current = {
                    "chr_id": chr_id,
                    "start": row.win_start,
                    "end": row.win_end,
                    "scores": {name: [val] for name, val in scores.items()},
                }
                continue
            if row.win_start <= current["end"]:
                current["end"] = max(current["end"], row.win_end)
                for name, val in scores.items():
                    current["scores"][name].append(val)
            else:
                region = {"chr_id": current["chr_id"], "start": current["start"], "end": current["end"]}
                for name, vals in current["scores"].items():
                    region[name] = float(np.mean(vals))
                region["n_windows"] = len(next(iter(current["scores"].values())))
                regions.append(region)
                current = {
                    "chr_id": chr_id,
                    "start": row.win_start,
                    "end": row.win_end,
                    "scores": {name: [val] for name, val in scores.items()},
                }
        if current is not None:
            region = {"chr_id": current["chr_id"], "start": current["start"], "end": current["end"]}
            for name, vals in current["scores"].items():
                region[name] = float(np.mean(vals))
            region["n_windows"] = len(next(iter(current["scores"].values())))
            regions.append(region)
    return pd.DataFrame(regions, columns=empty_cols)


def call_group_regions(windows_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        group: call_regions(
            windows_df,
            mask=windows_df["group"] == group,
            score_cols=GROUP_SCORE_COLS[group],
        )
        for group in GROUP_ORDER
    }


def _empty_regions_df(score_cols: dict[str, str] | None = None) -> pd.DataFrame:
    mean_names = list((score_cols or {"mean_score": ""}).keys())
    return pd.DataFrame(columns=["chr_id", "start", "end", *mean_names, "n_windows"])


def build_chrom_y_positions(chromosomes: list[str], spacing: float = 1.0) -> dict[str, float]:
    ordered = list(reversed(chromosomes))
    return {chrom: spacing * (len(chromosomes) - i) for i, chrom in enumerate(ordered)}


def _plot_score_line(ax, chr_windows: pd.DataFrame, score_col: str, y: float, color: str):
    scores = chr_windows[score_col].to_numpy()
    score_span = max(scores.max() - scores.min(), 1e-6)
    score_y = y + (scores - scores.min()) / score_span * 0.16 - 0.08
    x_mb = chr_windows["center"].to_numpy() / 1e6
    ax.plot(x_mb, score_y, color=color, linewidth=0.8, alpha=0.85, zorder=2)


def plot_group_tracks(
    windows_df: pd.DataFrame,
    region_layers: list[tuple[str, pd.DataFrame]],
    chromosomes: list[str],
    output_path: Path,
    figsize: tuple[float, float] = (16.0, 10.0),
    *,
    show_prob_curves: bool = True,
    show_legend: bool = True,
    y_labels_only: bool = False,
    region_color_overrides: dict[str, str] | None = None,
    show_x_grid: bool = True,
    hide_top_right_spines: bool = False,
    chrom_spacing: float = 1.0,
    bar_height_frac: float = 0.55,
    true_chr_lengths: dict[str, int] | None = None,
    also_save_pdf: bool = False,
    region_alpha: float = 0.75,
    region_linewidth: float = 0,
    annotations_df: pd.DataFrame | None = None,
    annotation_text_italic: bool = True,
    annotation_text_color: str = "black",
    annotation_line_color: str = "black",
    annotation_fontsize: float = 13,
    annotation_line_height_frac: float = 1.18,
) -> None:
    y_positions = build_chrom_y_positions(chromosomes, spacing=chrom_spacing)
    chr_lengths = windows_df.groupby("chr_id")["win_end"].max().to_dict()
    if true_chr_lengths:
        for chrom, length_bp in true_chr_lengths.items():
            if length_bp > 0:
                chr_lengths[chrom] = int(length_bp)
    max_len_mb = max(chr_lengths.values()) / 1e6
    bar_height = bar_height_frac * chrom_spacing

    fig, ax = plt.subplots(figsize=figsize)
    legend_handles = []
    if show_prob_curves:
        legend_handles.extend(
            [
                Line2D([0], [0], color=PROB_JAP_COLOR, alpha=0.85, label="Aggregated prob_jap"),
                Line2D([0], [0], color=PROB_IND_COLOR, alpha=0.85, label="Aggregated prob_ind"),
            ]
        )
    if show_legend:
        for group_name, _ in region_layers:
            style = GROUP_STYLES.get(group_name, GROUP_STYLES[GROUP_IND])
            color = (region_color_overrides or {}).get(group_name, style["color"])
            legend_handles.append(
                Patch(facecolor=color, edgecolor="none", alpha=region_alpha, label=style["label"])
            )

    for chrom in chromosomes:
        y = y_positions[chrom]
        chr_len_mb = chr_lengths.get(chrom, 0) / 1e6
        ax.barh(
            y,
            width=chr_len_mb,
            left=0.0,
            height=0.012 * chrom_spacing,
            color="#bdbdbd",
            alpha=1.0,
            edgecolor="none",
            linewidth=0,
            zorder=1,
        )
        chr_windows = windows_df[windows_df["chr_id"] == chrom]
        if not chr_windows.empty:
            if show_prob_curves:
                _plot_score_line(ax, chr_windows, "topk_mean_jap", y + 0.08 * chrom_spacing, PROB_JAP_COLOR)
                _plot_score_line(ax, chr_windows, "topk_mean_ind", y - 0.08 * chrom_spacing, PROB_IND_COLOR)
            for group_name, regions_df in region_layers:
                if regions_df.empty:
                    continue
                style = GROUP_STYLES.get(group_name, GROUP_STYLES[GROUP_IND])
                color = (region_color_overrides or {}).get(group_name, style["color"])
                for row in regions_df[regions_df["chr_id"] == chrom].itertuples(index=False):
                    ax.barh(
                        y,
                        width=(row.end - row.start) / 1e6,
                        left=row.start / 1e6,
                        height=bar_height,
                        color=color,
                        alpha=region_alpha,
                        edgecolor="none",
                        linewidth=region_linewidth,
                        zorder=3,
                    )

    if annotations_df is not None and not annotations_df.empty:
        for ann in annotations_df.itertuples(index=False):
            y_center = y_positions.get(ann.chr_id)
            if y_center is None:
                continue
            left_mb = ann.start / 1e6
            width_mb = (ann.end - ann.start) / 1e6
            x_center = left_mb + width_mb / 2
            gene_half = bar_height * annotation_line_height_frac / 2
            ax.vlines(
                x_center,
                y_center - gene_half,
                y_center + gene_half,
                colors=annotation_line_color,
                linewidth=1.6,
                zorder=6,
            )
            ax.annotate(
                ann.label,
                xy=(x_center, y_center - gene_half),
                xytext=(4, -2),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=annotation_fontsize,
                color=annotation_text_color,
                fontstyle="italic" if annotation_text_italic else "normal",
                fontweight="normal" if annotation_text_italic else "bold",
                zorder=7,
                annotation_clip=False,
            )

    y_ticks = [y_positions[c] for c in reversed(chromosomes)]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(list(reversed(chromosomes)))
    ax.set_xlim(0, max_len_mb)
    y_max = max(y_positions.values())
    ax.set_ylim(0.3 * chrom_spacing, y_max + 0.35 * chrom_spacing)
    ax.set_xlabel("Position (Mb)")
    if y_labels_only:
        ax.set_ylabel("")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, width=0)
    else:
        ax.set_ylabel("Chromosome")
    if hide_top_right_spines:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if show_x_grid:
        ax.grid(axis="x", alpha=0.25)
    if show_legend and legend_handles:
        ax.legend(handles=legend_handles, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if also_save_pdf:
        fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _ind_genome_plot_specs(group_regions: dict[str, pd.DataFrame]) -> list[tuple[str, list[tuple[str, pd.DataFrame]], str, dict]]:
    # 紧凑画布、无概率曲线、区段实心填色，并显示图例。
    no_prob_style = {
        "show_prob_curves": False,
        "show_legend": True,
        "figsize": (16.0, 5.80),
        "region_alpha": 1.0,
    }
    return [
        (
            GROUP_IND,
            [(GROUP_IND, group_regions[GROUP_IND])],
            f"group_{GROUP_IND.lower()}_genome_plot.png",
            {
                **no_prob_style,
                "annotation_text_italic": True,
                "annotation_text_color": "black",
                "annotation_line_color": "black",
                "annotation_fontsize": 13,
                "annotation_line_height_frac": 1.18,
            },
        ),
        (
            GROUP_JAP,
            [(GROUP_JAP, group_regions[GROUP_JAP])],
            f"group_{GROUP_JAP.lower()}_genome_plot.png",
            no_prob_style,
        ),
        (
            GROUP_UNCERTAIN,
            [(GROUP_UNCERTAIN, group_regions[GROUP_UNCERTAIN])],
            f"group_{GROUP_UNCERTAIN}_genome_plot.png",
            no_prob_style,
        ),
        (
            "all",
            [(g, group_regions[g]) for g in GROUP_ORDER],
            "group_all_genome_plot.png",
            no_prob_style,
        ),
    ]


def _parse_fasta_header_fields(header: str) -> tuple[str | None, int | None]:
    ori_match = re.search(r"OriSeqID=([^\s]+)", header)
    len_match = re.search(r"Len=(\d+)", header)
    chr_id = ori_match.group(1) if ori_match else None
    length = int(len_match.group(1)) if len_match else None
    return chr_id, length


def load_chromosome_lengths_from_fasta(
    fasta_path: Path,
    chromosomes: list[str] | None = None,
) -> tuple[dict[str, int], dict[str, str]]:
    """从 FASTA 读取 Chr01–Chr12 的真实长度及对应序列名（FASTA seq_id）。"""
    allowed = set(chromosomes or CHROMOSOMES)
    lengths: dict[str, int] = {}
    chrom_names: dict[str, str] = {}
    fasta_path = Path(fasta_path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA not found: {fasta_path}")

    open_fn = gzip.open if fasta_path.name.endswith(".gz") else open
    current_header = ""
    seq_len = 0

    def flush_record() -> None:
        nonlocal current_header, seq_len
        if not current_header:
            return
        seq_id = current_header.split()[0]
        ori_chr_id, header_len = _parse_fasta_header_fields(current_header)
        if ori_chr_id:
            ori_chr_id = normalize_chr_name(ori_chr_id)
        chr_id = ori_chr_id if ori_chr_id in allowed else parse_chrom_id(current_header or seq_id)
        if chr_id not in allowed:
            current_header = ""
            seq_len = 0
            return
        length_bp = header_len if header_len is not None else seq_len
        if length_bp > 0:
            chr_key = str(chr_id)
            lengths[chr_key] = int(length_bp)
            chrom_names[chr_key] = seq_id
        current_header = ""
        seq_len = 0

    with open_fn(fasta_path, "rt") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush_record()
                current_header = line[1:].strip()
            else:
                seq_len += len(line)
        flush_record()

    if not lengths:
        raise ValueError(f"No chromosome lengths parsed from FASTA: {fasta_path}")
    return lengths, chrom_names


def write_chromosome_lengths(
    chr_lengths: dict[str, int],
    chr_names: dict[str, str],
    output_dir: Path,
    chromosomes: list[str],
) -> Path:
    rows = [
        {
            "chr_id": c,
            "chrom_name": chr_names.get(c, ""),
            "length_bp": int(chr_lengths.get(c, 0)),
        }
        for c in chromosomes
        if c in chr_lengths
    ]
    out_path = output_dir / "chromosome_lengths.tsv"
    pd.DataFrame(rows, columns=["chr_id", "chrom_name", "length_bp"]).to_csv(out_path, sep="\t", index=False)
    return out_path


def compute_introgression_proportions(
    windows_df: pd.DataFrame,
    chromosomes: list[str],
) -> pd.DataFrame:
    total_windows_overall = int(len(windows_df))
    rows: list[dict[str, object]] = []

    for group_name in GROUP_ORDER:
        win_by_chr = (
            windows_df.loc[windows_df["group"] == group_name, "chr_id"]
            .astype(str)
            .value_counts()
            .astype(int)
            .to_dict()
        )
        total_win_by_chr = windows_df["chr_id"].astype(str).value_counts().astype(int).to_dict()
        n_windows_total = int((windows_df["group"] == group_name).sum())
        rows.append(
            {
                "scope": "overall",
                "chr_id": "ALL",
                "group": group_name,
                "is_introgression": group_name == GROUP_IND,
                "n_windows": n_windows_total,
                "all_windows": total_windows_overall,
                "window_pct": (n_windows_total / total_windows_overall * 100.0) if total_windows_overall else 0.0,
            }
        )
        for chrom in chromosomes:
            n_windows_chr = int(win_by_chr.get(chrom, 0))
            all_windows_chr = int(total_win_by_chr.get(chrom, 0))
            rows.append(
                {
                    "scope": "chromosome",
                    "chr_id": chrom,
                    "group": group_name,
                    "is_introgression": group_name == GROUP_IND,
                    "n_windows": n_windows_chr,
                    "all_windows": all_windows_chr,
                    "window_pct": (n_windows_chr / all_windows_chr * 100.0) if all_windows_chr else 0.0,
                }
            )

    cols = [
        "scope",
        "chr_id",
        "group",
        "is_introgression",
        "n_windows",
        "all_windows",
        "window_pct",
    ]
    return pd.DataFrame(rows, columns=cols)


def write_introgression_proportions(proportions_df: pd.DataFrame, output_dir: Path) -> Path:
    out_path = output_dir / "introgression_proportions.tsv"
    proportions_df.to_csv(out_path, sep="\t", index=False, float_format="%.6f")
    intro = proportions_df[
        (proportions_df["group"] == GROUP_IND) & (proportions_df["is_introgression"])
    ]
    overall = intro[intro["scope"] == "overall"]
    if not overall.empty:
        row = overall.iloc[0]
        print(
            f"introgression[{GROUP_IND}] overall: {row['window_pct']:.4f}% "
            f"({int(row['n_windows'])}/{int(row['all_windows'])} windows)"
        )
    for _, row in intro[intro["scope"] == "chromosome"].sort_values("chr_id").iterrows():
        print(
            f"introgression[{GROUP_IND}] {row['chr_id']}: {row['window_pct']:.4f}% "
            f"({int(row['n_windows'])}/{int(row['all_windows'])} windows)"
        )
    print(f"introgression proportions: {out_path}")
    return out_path


def run_analysis(
    raw_df: pd.DataFrame,
    output_dir: Path,
    config: DualConfig,
    window_size: int,
    window_step: int,
    segment_size: int,
    top_k: int,
    fasta_file: str,
    min_segments: int = 1,
    annotation_gff: str | None = None,
) -> None:
    if not fasta_file:
        raise ValueError("--fasta is required")

    prob_cols = [config.prob_cols["jap"], config.prob_cols["ind"]]
    segments_df = prepare_segments(raw_df, chromosomes=CHROMOSOMES, prob_cols=prob_cols)
    output_dir.mkdir(parents=True, exist_ok=True)

    windows_df = aggregate_all_windows(
        segments_df,
        prob_cols=prob_cols,
        window_size=window_size,
        window_step=window_step,
        segment_size=segment_size,
        top_k=top_k,
        min_segments=min_segments,
    )
    windows_df = mark_window_groups(windows_df, config)
    group_regions = call_group_regions(windows_df)
    chr_lengths, chr_names = load_chromosome_lengths_from_fasta(
        Path(fasta_file), chromosomes=CHROMOSOMES
    )
    print(f"chromosome lengths source: FASTA ({fasta_file})")

    annotations_df = pd.DataFrame()
    if annotation_gff:
        gff_path = resolve_repo_path(annotation_gff)
        if not gff_path.exists():
            raise FileNotFoundError(f"Annotation GFF not found: {annotation_gff}")
        seqid_to_chr = build_seqid_to_chr_map(
            raw_df["chrom"] if "chrom" in raw_df.columns else None,
            chr_names=chr_names,
        )
        annotations_df = load_gene_annotations(
            gff_path,
            seqid_to_chr=seqid_to_chr,
            chromosomes=CHROMOSOMES,
        )
        if annotations_df.empty:
            print(f"warning: annotation GFF provided but no gene features mapped: {annotation_gff}")
        else:
            print(f"annotations: {len(annotations_df)} gene(s) from {annotation_gff}")
            print(annotations_df[["chr_id", "start", "end", "label"]].to_string(index=False))

    windows_path = output_dir / "group_windows.tsv"
    windows_df.to_csv(windows_path, sep="\t", index=False)
    print(f"windows: {windows_path} ({len(windows_df)} rows)")
    print(f"plot_x={PLOT_X_MODE}  region_mode=overlap  aggregate(top-k={top_k})")
    print(f"rule: {threshold_rule_text(config)}")
    print(f"thresholds={config.thresholds}")

    for group_name in GROUP_ORDER:
        regions_df = group_regions[group_name]
        if regions_df.empty:
            regions_df = _empty_regions_df(GROUP_SCORE_COLS[group_name])
        regions_path = output_dir / f"group_{group_name.lower()}_regions.bed"
        regions_df.to_csv(regions_path, sep="\t", index=False)
        n_win = int((windows_df["group"] == group_name).sum())
        print(f"regions[{group_name}]: {regions_path} ({len(regions_df)} regions, {n_win} windows)")

    for plot_group, layers, plot_name, style_kwargs in _ind_genome_plot_specs(group_regions):
        plot_path = output_dir / plot_name
        plot_kwargs = {
            "windows_df": windows_df,
            "region_layers": layers,
            "chromosomes": CHROMOSOMES,
            "output_path": plot_path,
            "true_chr_lengths": chr_lengths,
        }
        if plot_group == GROUP_IND and not annotations_df.empty:
            plot_kwargs["annotations_df"] = annotations_df
        style_kwargs = dict(style_kwargs or {})
        figsize = style_kwargs.pop("figsize", None)
        if figsize is not None:
            plot_kwargs["figsize"] = figsize
        plot_kwargs.update(style_kwargs)
        plot_group_tracks(**plot_kwargs)
        print(f"plot: {plot_path}")
        if (style_kwargs or {}).get("also_save_pdf"):
            print(f"plot: {plot_path.with_suffix('.pdf')}")

    chr_len_path = write_chromosome_lengths(
        chr_lengths, chr_names, output_dir, chromosomes=CHROMOSOMES
    )
    print(f"chromosome lengths: {chr_len_path}")
    proportions_df = compute_introgression_proportions(
        windows_df=windows_df,
        chromosomes=CHROMOSOMES,
    )
    write_introgression_proportions(proportions_df, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="双阈值双类分组血缘渗入分析（center 绘图 + overlap 区域融合）"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config_tuning.yaml",
        help="配置文件；阈值读取 integrate.thresholds，窗口参数读取 analysis",
    )
    parser.add_argument("--input-tsv", required=True, help="inference_labels.bed.tsv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--fasta",
        type=str,
        required=True,
        help="参考基因组 FASTA（必填）；读取 Chr01–Chr12 真实长度与序列名映射",
    )
    parser.add_argument("--threshold", default="", help="Optional override: thr_jap,thr_ind")
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--window-step", type=int, default=None)
    parser.add_argument("--segment-size", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--annotation-gff",
        type=str,
        default=DEFAULT_ANNOTATION_GFF,
        help="基因注释 GFF（相对路径）；在 Ind 基因组图上标注 Chalk5",
    )
    return parser.parse_args()


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    analysis_cfg = load_analysis_config(str(config_path))
    if args.threshold.strip():
        analysis_cfg["threshold"] = args.threshold.strip()
    if args.window_size is not None:
        analysis_cfg["window_size"] = args.window_size
    if args.window_step is not None:
        analysis_cfg["window_step"] = args.window_step
    if args.segment_size is not None:
        analysis_cfg["segment_size"] = args.segment_size
    if args.top_k is not None:
        analysis_cfg["top_k"] = args.top_k

    raw_df = pd.read_csv(Path(args.input_tsv), sep="\t")
    config = build_dual_config(analysis_cfg["threshold"], list(raw_df.columns))
    print(f"config: {config_path}")
    print(f"thresholds (integrate.thresholds): {config.thresholds}")
    run_analysis(
        raw_df=raw_df,
        output_dir=Path(args.output_dir),
        config=config,
        window_size=analysis_cfg["window_size"],
        window_step=analysis_cfg["window_step"],
        segment_size=analysis_cfg["segment_size"],
        top_k=analysis_cfg["top_k"],
        fasta_file=args.fasta,
        annotation_gff=args.annotation_gff or None,
    )


if __name__ == "__main__":
    main()
