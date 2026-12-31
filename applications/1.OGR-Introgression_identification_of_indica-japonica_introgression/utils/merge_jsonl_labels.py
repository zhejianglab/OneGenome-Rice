"""Merge inference label TSV with JSONL coordinates and assign Jap/Ind/uncertain groups."""
from __future__ import annotations

import json
import os
from typing import Any, Sequence

import numpy as np
import pandas as pd

DualThreshold = tuple[float, float]
GROUP_JAP = "Jap"
GROUP_IND = "Ind"
GROUP_UNCERTAIN = "uncertain"


def read_jsonl_file(jsonl_path: str, drop_keys: Sequence[str] | None = None) -> list[dict[str, Any]]:
    drop = set(drop_keys or ())
    records: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for key in drop:
                obj.pop(key, None)
            records.append(obj)
    return records


def serialize_ground_truth(label: Any) -> str:
    if isinstance(label, (list, tuple)):
        return ",".join(str(int(x)) if float(x).is_integer() else str(x) for x in label)
    if isinstance(label, str):
        return label
    if label is None:
        return ""
    if isinstance(label, (int, float)) and float(label).is_integer():
        return str(int(label))
    return str(label)


def extract_coords_from_jsonl_record(record: dict[str, Any]) -> tuple[Any, Any, Any, str, Any]:
    if {"seq_id", "start", "end"}.issubset(record):
        chrom = record["seq_id"]
        start = record["start"]
        end = record["end"]
    elif "query_info_id" in record and "seq_start_end" in record:
        chrom = record["query_info_id"]
        start, end = record["seq_start_end"]
    elif {"query_info_id", "start", "end"}.issubset(record):
        chrom = record["query_info_id"]
        start = record["start"]
        end = record["end"]
    else:
        raise KeyError(
            "jsonl record must contain seq_id/start/end or query_info_id/seq_start_end"
        )
    ground_truth = serialize_ground_truth(record.get("label"))
    source = record.get("source")
    return chrom, start, end, ground_truth, source


def normalize_applied_threshold(threshold: Sequence[float]) -> DualThreshold:
    if not isinstance(threshold, (list, tuple)) or len(threshold) != 2:
        raise ValueError(f"expected 2 thresholds [thr_jap, thr_ind], got {threshold}")
    return float(threshold[0]), float(threshold[1])


def assign_jap_ind_group(prob_jap: float, prob_ind: float, threshold: Sequence[float]) -> str:
    thr_jap, thr_ind = normalize_applied_threshold(threshold)
    if prob_jap >= thr_jap and prob_ind < thr_ind:
        return GROUP_JAP
    if prob_jap < thr_jap and prob_ind >= thr_ind:
        return GROUP_IND
    return GROUP_UNCERTAIN


def _resolve_prob_columns(df: pd.DataFrame) -> tuple[str, str]:
    if {"prob_jap", "prob_ind"}.issubset(df.columns):
        return "prob_jap", "prob_ind"
    if {"prob_0", "prob_1"}.issubset(df.columns):
        return "prob_0", "prob_1"
    raise KeyError("labels TSV must contain prob_jap/prob_ind (or prob_0/prob_1 before rename)")


def merge_labels_tsv_with_jsonl(
    labels_path: str,
    jsonl_path: str,
    threshold: Sequence[float],
    output_path: str | None = None,
) -> str:
    labels_path = os.path.abspath(labels_path)
    jsonl_path = os.path.abspath(jsonl_path)
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(labels_path)
    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(jsonl_path)

    labels_df = pd.read_csv(labels_path, sep="\t")
    jsonl_records = read_jsonl_file(jsonl_path, drop_keys=("sequence",))
    if len(labels_df) != len(jsonl_records):
        raise KeyError(
            f"Row count mismatch: labels TSV has {len(labels_df)} rows, "
            f"jsonl has {len(jsonl_records)} rows"
        )

    prob_jap_col, prob_ind_col = _resolve_prob_columns(labels_df)
    rows: list[dict[str, Any]] = []
    for label_row, jsonl_item in zip(labels_df.itertuples(index=False), jsonl_records):
        row_dict = label_row._asdict()
        chrom, start, end, ground_truth, _ = extract_coords_from_jsonl_record(jsonl_item)
        prob_jap = float(row_dict[prob_jap_col])
        prob_ind = float(row_dict[prob_ind_col])
        group = assign_jap_ind_group(prob_jap, prob_ind, threshold)
        rows.append(
            {
                "chrom": chrom,
                "start": start,
                "end": end,
                "ground_truth": ground_truth,
                "prob_jap": prob_jap,
                "prob_ind": prob_ind,
                "group": group,
            }
        )

    bed_df = pd.DataFrame(rows)[
        ["chrom", "start", "end", "ground_truth", "prob_jap", "prob_ind", "group"]
    ]
    if output_path is None:
        output_path = os.path.join(os.path.dirname(labels_path), "inference_labels.bed.tsv")
    else:
        output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    bed_df.to_csv(output_path, sep="\t", index=False)
    return output_path
