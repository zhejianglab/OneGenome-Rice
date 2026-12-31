#!/usr/bin/env python3
"""Convert 8 kb inference TSV to jap/ind probabilities and merge JSONL coordinates."""
import argparse
import os
import sys

import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.inference_export import export_from_inference_results_tsv
from utils.merge_jsonl_labels import merge_labels_tsv_with_jsonl


def load_integrate_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    integrate = config.get("integrate") or {}
    if "thresholds" not in integrate:
        raise ValueError("config.integrate.thresholds is required")
    thresholds = integrate["thresholds"]
    if not isinstance(thresholds, (list, tuple)) or len(thresholds) != 2:
        raise ValueError("config.integrate.thresholds must be [thr_jap, thr_ind]")
    return {"thresholds": [float(x) for x in thresholds]}


def run_integrate(tsv_path, jsonl_path, output_dir, thresholds):
    result = export_from_inference_results_tsv(
        tsv_path=tsv_path,
        output_dir=output_dir,
        threshold=thresholds,
    )
    bed_path = os.path.join(output_dir, "inference_labels.bed.tsv")
    bed_path = merge_labels_tsv_with_jsonl(
        labels_path=result["labels_path"],
        jsonl_path=jsonl_path,
        threshold=result["applied_threshold"],
        output_path=bed_path,
    )
    print(f"num_samples        : {result['num_samples']}")
    print(f"applied_threshold  : {result['applied_threshold']}")
    print(f"labels_path        : {result['labels_path']}")
    print(f"bed_labels_path    : {bed_path}")
    result["bed_labels_path"] = bed_path
    return result


def parse_args():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    parser = argparse.ArgumentParser(
        description="Export jap/ind probabilities and merge 8 kb JSONL coordinates."
    )
    parser.add_argument("--config", type=str, default=os.path.join(repo_root, "configs", "config_tuning.yaml"))
    parser.add_argument("--tsv", required=True, help="inference_results_*.tsv")
    parser.add_argument("--jsonl", required=True, help="JSONL used for inference, with seq_id/start/end")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--threshold", default="", help="Optional override: thr_jap,thr_ind")
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    config_path = args.config if os.path.isabs(args.config) else os.path.join(repo_root, args.config)
    if args.threshold.strip():
        thresholds = [float(x.strip()) for x in args.threshold.split(",")]
        if len(thresholds) != 2:
            raise ValueError("--threshold must be thr_jap,thr_ind")
    else:
        thresholds = load_integrate_config(config_path)["thresholds"]
    output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.tsv))
    print(f"config: {config_path}")
    print(f"thresholds [jap, ind]: {thresholds}")
    run_integrate(args.tsv, args.jsonl, output_dir, thresholds)


if __name__ == "__main__":
    main()
