#!/usr/bin/env python3
"""Plot merged raw MWU P statistics without model/GPU dependencies.

Coordinates are 1-based reference positions, including for sparse fixtures.
The chromosome display retains the maximum -log10(raw P) in each globally
anchored display bin; regional curves are unbinned. Neither plot uses BH q.
R7 gene bodies and the centres of the 40-kb Wx/ALK regions come exclusively
from data.annotation_gff. Missing regions/known coordinates are skipped.

Only the seven required NPZ members are extracted, once each. P=0 (or P below
1e-300) is displayed at 300; nonfinite/out-of-range P values are not plotted.
Known-variant TSV values retain the original raw P and signed Cohen's d.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "lib"))
sys.path.insert(0, str(SCRIPT_DIR))
from config_utils import load_config, resolve_path  # noqa: E402
from summarize_genes import read_genes  # noqa: E402

DIRECTIONS = ("fwd", "rev", "sum")
COLORS = {"fwd": "#4874CB", "rev": "#75BD42", "sum": "#EE822F"}
LABELS = {"fwd": "F", "rev": "RC", "sum": "Sum"}
TARGETS = {"LOC_Os06g04200": "Wx", "LOC_Os06g12450": "ALK"}
KNOWN_VARIANTS = ((1_765_761, "splice-site SNP"),
                  (1_767_006, "23-bp duplication"))
STATS_KEYS = tuple(f"{direction}_{field}" for direction in DIRECTIONS
                   for field in ("mwu_p", "cohen_d"))
TABLE_FIELDS = ("position_1based", "variant", "direction", "raw_mwu_p",
                "cohen_d", "abs_cohen_d")
REGION_WIDTH = 40_000


def load_stats(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract each required member once and close the compressed archive."""
    with np.load(path, allow_pickle=False) as archive:
        missing = {"positions", *STATS_KEYS}.difference(archive.files)
        if missing:
            raise ValueError(f"Stats archive lacks required arrays: {', '.join(sorted(missing))}")
        positions = np.asarray(archive["positions"])
        data = {key: np.asarray(archive[key]) for key in STATS_KEYS}
    if positions.ndim != 1 or positions.size == 0:
        raise ValueError("positions must be a nonempty 1-D array")
    if not np.issubdtype(positions.dtype, np.integer):
        raise ValueError("positions must contain 1-based integers")
    if np.any(positions < 1) or np.any(positions[1:] <= positions[:-1]):
        raise ValueError("positions must be positive and strictly increasing")
    for key, values in data.items():
        if values.shape != positions.shape:
            raise ValueError(f"{key} must have the same 1-D shape as positions")
        if values.dtype.kind not in "fiu":
            raise ValueError(f"{key} must be a real numeric array")
    return positions, data


def raw_p_scores(values: np.ndarray) -> np.ndarray:
    """Return -log10(raw P), with a documented zero floor and invalids as NaN."""
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values) & (values >= 0) & (values <= 1)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    result[valid] = -np.log10(np.maximum(values[valid], 1e-300))
    return result


def bin_max(positions: np.ndarray, values: np.ndarray, start: int, end: int,
            bin_bp: int) -> tuple[np.ndarray, np.ndarray]:
    """Finite maxima in 1-based bins [1, bin_bp], ...; return centres in Mb."""
    if bin_bp <= 0:
        raise ValueError("bin size must be positive")
    left = int(np.searchsorted(positions, start))
    right = int(np.searchsorted(positions, end, side="right"))
    pos, val = positions[left:right], values[left:right]
    valid = np.isfinite(val)
    if not valid.any():
        return np.array([], dtype=float), np.array([], dtype=float)
    # Sorted coordinates allow a linear reduction over occupied bins without
    # sorting, a per-base inverse index, or allocation across unobserved gaps.
    ids = (pos[valid] - 1) // bin_bp
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    maxima = np.maximum.reduceat(val[valid], starts)
    return (ids[starts] * bin_bp + (bin_bp + 1) / 2) / 1e6, maxima


def region_bounds(gene: dict, width: int = REGION_WIDTH) -> tuple[int, int]:
    """An inclusive, exactly width-bp interval centred on the annotated gene."""
    if width <= 0:
        raise ValueError("region width must be positive")
    midpoint = (gene["start"] + gene["end"]) // 2
    start = max(1, midpoint - width // 2 + 1)
    return start, start + width - 1


def style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D8DCE5", linewidth=0.55, alpha=0.65)
    ax.set_axisbelow(True)


def draw_gene_track(ax, genes: list[dict], start: int, end: int,
                    chromosome: str = "Chr6") -> None:
    """Draw R7 gene-body intervals with strand arrows, not inferred exons."""
    visible = sorted((gene for gene in genes
                      if gene["start"] <= end and gene["end"] >= start),
                     key=lambda gene: (gene["start"], gene["gene_id"]))
    # Greedy lanes keep overlapping bodies/nearby labels apart.
    lane_ends: list[int] = []
    for gene in visible:
        left, right = max(start, gene["start"]), min(end, gene["end"])
        lane = next((i for i, stop in enumerate(lane_ends) if left > stop + 1500),
                    len(lane_ends))
        if lane == len(lane_ends):
            lane_ends.append(right)
        else:
            lane_ends[lane] = right
        y = -lane
        color = ("#EE822F" if gene["alias"] == "Wx" else
                 "#F2BA02" if gene["alias"] == "ALK" else "#8C929C")
        ax.plot([left / 1e6, right / 1e6], [y, y], color=color,
                linewidth=3, solid_capstyle="butt")
        if gene["strand"] in {"+", "-"}:
            ax.plot((right if gene["strand"] == "+" else left) / 1e6, y,
                    marker=">" if gene["strand"] == "+" else "<",
                    color=color, markersize=4)
        ax.text((left + right) / 2e6, y + 0.14,
                gene["alias"] or gene["gene_id"], ha="center", va="bottom",
                fontsize=7, color=color)
    ax.set_ylim(-max(1, len(lane_ends)) + 0.4, 0.65)
    ax.set_xlim(start / 1e6, end / 1e6)
    ax.set_yticks([])
    ax.set_ylabel("R7 genes", fontsize=8)
    ax.set_xlabel(f"{chromosome} position (Mb)")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_figure(fig, output: Path) -> list[Path]:
    """Save deterministic PNG/PDF output and always release the figure."""
    paths = [output.with_suffix(".png"), output.with_suffix(".pdf")]
    try:
        fig.savefig(paths[0], dpi=180, metadata={"Software": "plot_manuscript"})
        fig.savefig(paths[1], metadata={"CreationDate": None, "ModDate": None})
    finally:
        plt.close(fig)
    return paths


def plot_landscape(positions: np.ndarray, data: dict[str, np.ndarray],
                   genes: list[dict], output: Path, bin_size: int = 5000,
                   chromosome: str = "Chr6") -> list[Path]:
    start, end = int(positions[0]), int(positions[-1])
    fig, ax = plt.subplots(figsize=(11.8, 3.8), layout="constrained")
    ymax = 1.0
    for direction in ("fwd", "rev"):
        x, y = bin_max(positions, raw_p_scores(data[f"{direction}_mwu_p"]),
                       start, end, bin_size)
        ax.plot(x, y, color=COLORS[direction], alpha=0.60, linewidth=0.8,
                label=LABELS[direction])
        if y.size:
            ymax = max(ymax, float(y.max()))
    for gene in genes:
        if gene["alias"] and gene["start"] <= end and gene["end"] >= start:
            color = "#EE822F" if gene["alias"] == "Wx" else "#F2BA02"
            ax.axvspan(gene["start"] / 1e6, gene["end"] / 1e6,
                       color=color, alpha=0.15, linewidth=0)
            ax.text((gene["start"] + gene["end"]) / 2e6, ymax * 1.05,
                    gene["alias"], color=color, ha="center", va="bottom")
    # Include the complete display bins so peaks in a very short fixture are
    # not accidentally hidden beyond its last observed coordinate.
    ax.set_xlim(((start - 1) // bin_size * bin_size) / 1e6,
                (((end - 1) // bin_size + 1) * bin_size) / 1e6)
    ax.set_ylim(0, ymax * 1.18)
    ax.set_xlabel(f"{chromosome} position (Mb)")
    ax.set_ylabel(f"{bin_size:,}-bp bin max −log₁₀(raw MWU P)")
    ax.set_title(f"{chromosome}: F/RC raw MWU P landscape")
    ax.legend(frameon=False, ncol=2)
    style_axis(ax)
    return save_figure(fig, output)


def plot_region(positions: np.ndarray, data: dict[str, np.ndarray],
                genes: list[dict], gene: dict, output: Path,
                chromosome: str = "Chr6") -> list[Path]:
    start, end = region_bounds(gene)
    left = int(np.searchsorted(positions, start))
    right = int(np.searchsorted(positions, end, side="right"))
    scores = {d: raw_p_scores(data[f"{d}_mwu_p"][left:right])
              for d in ("fwd", "rev")}
    if not any(np.isfinite(y).any() for y in scores.values()):
        print(f"Skipping {gene['alias']} region: no finite raw P in {start}-{end}")
        return []
    fig, (ax, track) = plt.subplots(2, 1, figsize=(10.2, 4.6), sharex=True,
                                  height_ratios=[3, 1], layout="constrained")
    for direction, y in scores.items():
        ax.plot(positions[left:right] / 1e6, y, color=COLORS[direction],
                alpha=0.60, linewidth=0.7, label=LABELS[direction])
    ax.axvspan(gene["start"] / 1e6, gene["end"] / 1e6,
               color="#EE822F" if gene["alias"] == "Wx" else "#F2BA02",
               alpha=0.12, linewidth=0)
    if gene["alias"] == "Wx":
        for position, _ in KNOWN_VARIANTS:
            if start <= position <= end:
                ax.axvline(position / 1e6, color="#F2BA02", linestyle="--",
                           linewidth=0.8)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("−log₁₀(raw MWU P)")
    ax.set_title(f"{gene['alias']}: 40-kb region (unbinned raw MWU P)")
    ax.legend(frameon=False, ncol=2)
    style_axis(ax)
    draw_gene_track(track, genes, start, end, chromosome)
    return save_figure(fig, output)


def known_variant_rows(positions: np.ndarray,
                       data: dict[str, np.ndarray]) -> list[dict]:
    """Exact coordinate matching: never treat a coordinate as an array index."""
    rows = []
    for position, label in KNOWN_VARIANTS:
        index = int(np.searchsorted(positions, position))
        if index >= positions.size or positions[index] != position:
            continue
        for direction in DIRECTIONS:
            p = float(data[f"{direction}_mwu_p"][index])
            d = float(data[f"{direction}_cohen_d"][index])
            rows.append({"position_1based": position, "variant": label,
                         "direction": direction, "raw_mwu_p": p,
                         "cohen_d": d, "abs_cohen_d": abs(d)})
    return rows


def plot_known_variants(positions: np.ndarray, data: dict[str, np.ndarray],
                        output: Path) -> list[Path]:
    rows = known_variant_rows(positions, data)
    table = output.with_suffix(".tsv")
    with table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_FIELDS, delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if not rows:
        print("Skipping known-variant barplots: neither coordinate is present")
        return [table]
    present = [(p, label) for p, label in KNOWN_VARIANTS
               if any(row["position_1based"] == p for row in rows)]
    x, width = np.arange(len(present)), 0.24
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), layout="constrained")
    for j, direction in enumerate(DIRECTIONS):
        subset = [row for row in rows if row["direction"] == direction]
        p_scores = raw_p_scores(np.array([row["raw_mwu_p"] for row in subset]))
        effects = np.array([row["abs_cohen_d"] for row in subset])
        effects[~np.isfinite(effects)] = np.nan
        for ax, values in zip(axes, (p_scores, effects)):
            ax.bar(x + (j - 1) * width, values, width,
                   color=COLORS[direction], label=LABELS[direction])
    for ax, ylabel in zip(axes, ("−log₁₀(raw MWU P)", "|Cohen's d|")):
        ax.set_xticks(x, [f"{label}\n{p:,}" for p, label in present])
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, ncol=3)
        style_axis(ax)
    fig.suptitle("Established Wx variant positions")
    return [table, *save_figure(fig, output)]


def generate_figures(cfg: dict, stats_path: str | Path, output_dir: str | Path,
                     bin_size: int = 5000, font: str | None = None) -> list[Path]:
    """Generate plots using only plotting-relevant config and small/large stats."""
    if bin_size <= 0:
        raise ValueError("bin size must be positive")
    positions, data = load_stats(stats_path)
    chromosome = cfg.get("chromosome", {})
    length = int(chromosome.get("analysis_length", positions[-1]))
    contig = str(chromosome.get("contig", "6"))
    name = chromosome.get("name", f"Chr{contig}")
    annotation = resolve_path(cfg, cfg["data"]["annotation_gff"])
    genes = [dict(gene_id=gid, alias=alias, start=start, end=end, strand=strand)
             for gid, alias, start, end, strand in read_genes(annotation, contig, length)]
    font_path = font or cfg["data"].get("font")
    font_name = "DejaVu Sans"
    if font_path:
        resolved_font = resolve_path(cfg, font_path)
        font_manager.fontManager.addfont(str(resolved_font))
        font_name = font_manager.FontProperties(fname=str(resolved_font)).get_name()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Ignore user matplotlibrc styling; no date metadata, random sampling,
    # custom font requirement, or display server is involved.
    with mpl.rc_context(rc=mpl.rcParamsDefault):
        mpl.rcParams.update({"font.family": "sans-serif",
                             "font.sans-serif": [font_name, "DejaVu Sans"],
                             "font.size": 9, "axes.titlesize": 10,
                             "pdf.fonttype": 42, "ps.fonttype": 42})
        paths = []
        if cfg.get("analysis", {}).get("mode", "full_chr6") == "full_chr6":
            paths = plot_landscape(positions, data, genes, output / "chr6_raw_mwu_landscape",
                                   bin_size, name)
        for gid, alias in TARGETS.items():
            gene = next((gene for gene in genes if gene["gene_id"] == gid), None)
            if gene is None:
                print(f"Skipping {alias} region: gene absent from configured annotation/interval")
                continue
            paths.extend(plot_region(positions, data, genes, gene,
                                     output / f"{alias}_40kb_raw_mwu", name))
        paths.extend(plot_known_variants(positions, data, output / "known_variants"))
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stats", required=True, help="merged statistics NPZ")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bin-size", type=int, default=5000, help="landscape display bin width (bp)")
    parser.add_argument("--font", help="optional TTF/OTF path relative to config; otherwise data.font or DejaVu Sans")
    args = parser.parse_args(argv)
    if args.bin_size <= 0:
        parser.error("--bin-size must be positive")
    paths = generate_figures(load_config(args.config), args.stats, args.output_dir,
                             args.bin_size, args.font)
    for path in paths:
        print(f"output: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
