"""Export jap/ind probabilities from inference TSV."""
from __future__ import annotations

import os
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch


def serialize_label_array(arr):
    if hasattr(arr, "tolist"):
        arr = arr.tolist()
    if isinstance(arr, (list, tuple, np.ndarray)):
        return ",".join(str(x) for x in np.asarray(arr).ravel())
    return str(arr)


def logits_to_probs(logits, input_is_prob=False):
    logits = np.asarray(logits, dtype=float)
    if logits.ndim == 1:
        logits = logits.reshape(-1, 1)
    if input_is_prob:
        return logits
    return torch.sigmoid(torch.tensor(logits)).numpy()


def parse_serialized_label(value) -> np.ndarray:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return np.asarray([value], dtype=float)
    text = str(value).strip()
    if text == "":
        return np.asarray([], dtype=float)
    return np.asarray([float(x) for x in text.split(",")], dtype=float)


def _sorted_prefixed_columns(columns, prefix: str):
    cols = [c for c in columns if str(c).startswith(prefix)]

    def _key(name: str) -> int:
        try:
            return int(str(name).split("_", 1)[1])
        except (IndexError, ValueError):
            return 10**9

    return sorted(cols, key=_key)


def load_inference_results_tsv(tsv_path: str) -> Tuple[np.ndarray, np.ndarray, bool]:
    df = pd.read_csv(tsv_path, sep="\t")
    if "labels" not in df.columns:
        raise ValueError(f"Column 'labels' not found in {tsv_path}")
    logit_cols = _sorted_prefixed_columns(df.columns, "logit_")
    prob_cols = _sorted_prefixed_columns(df.columns, "prob_")
    if logit_cols:
        score_cols = logit_cols
        input_is_prob = False
    elif {"prob_jap", "prob_ind"}.issubset(df.columns):
        score_cols = ["prob_jap", "prob_ind"]
        input_is_prob = True
    elif prob_cols:
        score_cols = prob_cols
        input_is_prob = True
    else:
        raise ValueError(f"No logit_* or prob_* columns found in {tsv_path}")

    scores = df[score_cols].to_numpy(dtype=float)
    parsed = [parse_serialized_label(v) for v in df["labels"].tolist()]
    widths = {arr.size for arr in parsed}
    if len(widths) != 1:
        raise ValueError(f"Inconsistent label widths in {tsv_path}: {widths}")
    label_width = next(iter(widths))
    labels = np.asarray([arr[0] for arr in parsed], dtype=float) if label_width == 1 else np.stack(parsed, axis=0)
    return scores, labels, input_is_prob


def export_from_inference_results_tsv(
    tsv_path: str,
    output_dir: Optional[str] = None,
    threshold: Any = None,
) -> dict:
    tsv_path = os.path.abspath(tsv_path)
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(tsv_path)

    basename = os.path.basename(tsv_path)
    ts = None
    if basename.startswith("inference_results_") and basename.endswith(".tsv"):
        ts = basename[len("inference_results_"):-len(".tsv")]
    elif basename.endswith(".tsv"):
        stem = basename[:-len(".tsv")]
        if stem and stem != "inference_results":
            ts = stem
    if output_dir is None:
        output_dir = os.path.dirname(tsv_path)
    os.makedirs(output_dir, exist_ok=True)

    scores, labels, input_is_prob = load_inference_results_tsv(tsv_path)
    num_samples = len(scores)
    probs = logits_to_probs(scores, input_is_prob=input_is_prob)
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    if probs.shape[1] != 2:
        raise ValueError(f"expected 2 probability columns [jap, ind], got shape {probs.shape}")

    thr_arr = np.asarray(threshold if threshold is not None else [0.5, 0.5], dtype=float).ravel()
    if thr_arr.size != 2:
        raise ValueError(f"threshold must be [thr_jap, thr_ind] with length 2, got {thr_arr.tolist()}")

    labels_name = f"inference_labels_{ts}.tsv" if ts else "inference_labels.tsv"
    labels_path = os.path.join(output_dir, labels_name)
    df_labels = pd.DataFrame(
        {
            "sample_idx": np.arange(num_samples),
            "labels": [serialize_label_array(labels[i]) for i in range(num_samples)],
            "prob_jap": probs[:, 0],
            "prob_ind": probs[:, 1],
        }
    )
    df_labels.to_csv(labels_path, sep="\t", index=False)
    return {
        "labels_path": labels_path,
        "applied_threshold": [float(thr_arr[0]), float(thr_arr[1])],
        "num_samples": num_samples,
    }
