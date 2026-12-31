"""Portable configuration and manifest helpers (paths relative to config file)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        cfg = json.load(handle)
    cfg["_config_path"] = str(path)
    cfg["_root"] = str(path.parent)
    mode = cfg.get("analysis", {}).get("mode", "full_chr6")
    # Keep demo and full manifests/results distinct, including direct subcommands.
    for key in ("bed", "tiles_tsv"):
        if not cfg.get("windows", {}).get(key):
            continue
        value = Path(cfg["windows"][key])
        if value.parent.name not in {"regions", "full_chr6"}:
            cfg["windows"][key] = str(value.parent / mode / value.name)
    if cfg.get("output", {}).get("run_root"):
        value = Path(cfg["output"]["run_root"])
        if value.name not in {"regions", "full_chr6"}:
            cfg["output"]["run_root"] = str(value / mode)
    return cfg


def resolve_path(cfg: Dict[str, Any], value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(cfg["_root"]) / path


def analysis_intervals(cfg: Dict[str, Any]) -> list[tuple[int, int]]:
    """BED output intervals; model context windows may extend beyond them."""
    if cfg.get("analysis", {}).get("mode", "full_chr6") == "full_chr6":
        return [(0, int(cfg["chromosome"]["analysis_length"]))]
    return sorted((int(r["start"]), int(r["end"])) for r in cfg["analysis"]["regions"])


def analysis_mode(cfg: Dict[str, Any]) -> str:
    return cfg.get("analysis", {}).get("mode", "full_chr6")


def bh_scope(cfg: Dict[str, Any]) -> str:
    extent = "all finite Chr6 positions" if analysis_mode(cfg) == "full_chr6" else "all finite positions in the union of demo regions (NOT chromosome-wide)"
    return extent + " independently for fwd, rev, and sum"


def validate_config_values(cfg: Dict[str, Any]) -> None:
    errors: List[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    def positive(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    chrom = cfg.get("chromosome", {})
    windows = cfg.get("windows", {})
    attention = cfg.get("attention", {})
    tiling = cfg.get("tiling", {})
    samples = cfg.get("samples", {})
    aggregation = cfg.get("aggregation", {})
    runtime = cfg.get("runtime", {})
    norm = attention.get("normalization", {})
    length, width, stride = chrom.get("analysis_length"), windows.get("length"), windows.get("stride")
    horizon, tile_size = attention.get("horizon"), tiling.get("tile_size")
    require(chrom.get("name") == "Chr6" and str(chrom.get("contig")) == "6", "this application scans Chr6 / contig 6")
    require(positive(length), "analysis_length must be a positive integer")
    mode = analysis_mode(cfg)
    require(mode in {"regions", "full_chr6"}, "analysis.mode must be regions or full_chr6")
    if mode == "regions":
        regions = cfg.get("analysis", {}).get("regions", [])
        require(isinstance(regions, list) and bool(regions), "regions mode requires nonempty analysis.regions")
        bounds = []
        for region in regions if isinstance(regions, list) else []:
            start, end = region.get("start"), region.get("end")
            valid = isinstance(start, int) and positive(end) and positive(length) and 0 <= start < end <= length
            require(valid, "region BED coordinates must satisfy 0 <= start < end <= analysis_length")
            if valid:
                bounds.append((start, end))
        bounds.sort()
        require(all(a[1] <= b[0] for a, b in zip(bounds, bounds[1:])), "analysis regions must not overlap")
    require(positive(width) and positive(length) and width <= length, "window length must be positive and <= analysis_length")
    require(positive(stride) and positive(width) and stride <= width, "stride must be positive and <= window length")
    require(windows.get("terminal_anchor") is True, "terminal_anchor must be true")
    require(positive(horizon) and positive(width) and horizon < width, "horizon must be positive and < window length")
    # This ensures overlapping windows cover both directions throughout the interior.
    require(positive(width) and positive(horizon) and positive(stride) and stride <= width - horizon,
            "stride must not exceed window length minus horizon")
    require(isinstance(attention.get("layer_index"), int), "layer_index must be an integer")
    require(attention.get("include_self") is True, "this workflow includes self attention")
    require(attention.get("kernel") == "fixed-horizon-full-causal-softmax", "unsupported attention kernel")
    require(norm.get("method") == "divide_by_uniform_causal_expectation", "uniform expectation normalization is required")
    require(norm.get("expectation") == "sum_{q=p}^{p+D} 1/(q+1)", "expected zero-based uniform expectation formula")
    require(norm.get("outside_kernel") is True, "normalization must be outside the kernel")
    require(norm.get("scope") == "token-index-within-window", "normalization scope must be token-index-within-window")
    policies = {
        "policy": "legacy_nonreference_diploid_consensus_explicit",
        "missing_genotype": "N_over_REF_span",
        "heterozygous_ref_alt": "choose_nonreference",
        "heterozygous_alt_alt": "choose_larger_allele_index",
        "deletion": "keep_anchor_and_mask_remaining_REF_bases_with_N",
        "complex": "use_ALT_anchor_and_mask_remaining_REF_bases_with_N",
        "insertion_coordinate": "map_all_inserted_tokens_to_anchor_reference_coordinate",
    }
    for key, supported in policies.items():
        require(cfg.get("consensus", {}).get(key) == supported, f"unsupported consensus.{key}; configuration cannot silently change the implemented reconstruction policy")
    require(positive(tile_size) and positive(width) and tile_size >= width, "tile size must be >= window length")
    require(positive(tile_size) and positive(stride) and tile_size % stride == 0, "tile size must be a multiple of stride")
    require(tiling.get("order", "coordinate") in {"coordinate", "wx_outward"}, "unsupported tile order")
    if tiling.get("order") == "wx_outward":
        anchor = tiling.get("anchor_position_1based")
        require(positive(anchor) and positive(length) and anchor <= length, "Wx-outward anchor must lie inside analysis interval")
    require(tiling.get("boundary_policy") == "trim_incomplete_direction", "boundary policy must trim incomplete horizons")
    require(positive(samples.get("count")), "samples.count must be positive")
    require(aggregation.get("insertion_collapse") == "mean", "insertion collapse must be mean")
    require(aggregation.get("output_dtype") == "float32", "output dtype must be float32")
    require(positive(runtime.get("batch_size")), "batch_size must be positive")
    require(positive(runtime.get("block_rows")), "block_rows must be positive")
    require(runtime.get("torch_dtype") in {"float32", "float16", "bfloat16"}, "unsupported torch_dtype")
    require(runtime.get("attn_implementation", "sdpa") in {"sdpa", "eager", "flash_attention_2"}, "unsupported attn_implementation")
    require(chrom.get("coordinate_system", {}).get("bed") == "0-based-half-open", "BED convention must be explicit")
    require(chrom.get("coordinate_system", {}).get("output_positions") == "1-based-reference", "output positions must be 1-based")
    for key in ("bed", "tiles_tsv"):
        require(bool(windows.get(key)), f"windows.{key} is required")
    for key in ("vcf", "fasta", "model", "annotation_gff"):
        require(bool(cfg.get("data", {}).get(key)), f"data.{key} is required")
    scope = cfg.get("data", {}).get("vcf_scope")
    require(scope in {"whole-chromosome", "context-windows"}, "data.vcf_scope must be whole-chromosome or context-windows")
    if scope == "context-windows":
        require(bool(cfg.get("data", {}).get("vcf_coverage")), "context-windows VCF requires data.vcf_coverage manifest")
    if errors:
        raise ValueError("Invalid config:\n- " + "\n- ".join(errors))


def read_windows(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for line_no, row in enumerate(csv.reader(handle, delimiter="\t"), 1):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 4:
                raise ValueError(f"{path}:{line_no}: expected 4 columns")
            rows.append({"chrom": row[0], "start": int(row[1]), "end": int(row[2]), "window_id": row[3]})
    return rows


def read_tiles(path: str | Path) -> List[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"tile_id", "chrom", "core_start", "core_end", "fwd_window_ids", "rev_window_ids", "window_ids"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"tile manifest lacks required columns: {sorted(required)}")
        rows = []
        for row in reader:
            item: Dict[str, Any] = dict(row)
            item["core_start"] = int(row["core_start"])
            item["core_end"] = int(row["core_end"])
            for key in ("fwd_window_ids", "rev_window_ids", "window_ids"):
                item[key] = [value for value in row[key].split(",") if value]
            rows.append(item)
    return rows


def comma_join(values: Iterable[str]) -> str:
    return ",".join(values)
