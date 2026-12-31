#!/usr/bin/env python3
"""Descriptive, centered representation diagnostics, not phenotype association tests.

Each NPZ contains embeddings [sample, layer, hidden], sample_ids and layer_indices.
F and RC are pooled separately, then averaged for the SAME accession. Hooks retain
only batch-pooled CPU arrays, never token-level hidden states or all-layer outputs.
Gene windows are midpoint +/- 8,000 or 32,000 bp (16/64 kb TOTAL reference span).
Consensus insertions can make token lengths exceed these reference spans.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from urllib.parse import unquote

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "lib"))
from config_utils import load_config, resolve_path, validate_config_values  # noqa: E402

LAYERS = (-6, -3, -2, -1)
GENES = {"Wx": "LOC_Os06g04200", "ALK": "LOC_Os06g12450"}
_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(sequence: str) -> str:
    return sequence.translate(_COMPLEMENT)[::-1]


def paired_embeddings(sequences, embed_batch, batch_size: int) -> dict[int, np.ndarray]:
    """Call embed_batch on aligned F/RC batches, preserving accession order/tails.

    batch_size bounds sequences per forward, not accession pairs per forward.
    Never interpret a whole-F-then-whole-RC array as even/odd pairs.
    """
    if batch_size < 1 or not sequences:
        raise ValueError("require a positive batch size and at least one sequence")
    chunks = {}
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        forward = embed_batch(batch)
        reverse = embed_batch([reverse_complement(sequence) for sequence in batch])
        if not forward or forward.keys() != reverse.keys() or (chunks and chunks.keys() != forward.keys()):
            raise ValueError("inconsistent layer keys across batches/directions")
        for layer in forward:
            fwd = np.asarray(forward[layer], dtype=np.float32)
            rev = np.asarray(reverse[layer], dtype=np.float32)
            if fwd.ndim != 2 or fwd.shape != rev.shape or len(fwd) != len(batch):
                raise ValueError("expected aligned [accession, hidden] F/RC embeddings")
            chunks.setdefault(layer, []).append(0.5 * fwd + 0.5 * rev)
    return {layer: np.concatenate(parts, axis=0) for layer, parts in chunks.items()}


def representation_metrics(embeddings: np.ndarray) -> dict[str, float]:
    """Covariance eigenvalues from centered SVD; no hidden-by-hidden covariance.

    top1 = max(lambda)/sum(lambda); PR = sum(lambda)^2/sum(lambda^2).
    A zero-variance (invariant) window has undefined top1/PR, reported as NaN.
    """
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) == 0 or not np.isfinite(values).all():
        raise ValueError("embeddings must be a finite, nonempty [sample, hidden] matrix")
    # Subtract an anchor first: exactly identical inputs stay exactly zero even
    # when summing repeated floating-point values would round their mean.
    centered = values - values[0]
    centered -= centered.mean(axis=0)
    eigenvalues = np.linalg.svd(centered, compute_uv=False) ** 2 / max(len(values) - 1, 1)
    total = float(eigenvalues.sum())
    if total == 0:
        return {"total_variance": 0.0, "top1_variance_ratio": float("nan"),
                "participation_ratio": float("nan")}
    proportions = eigenvalues / total
    return {"total_variance": total, "top1_variance_ratio": float(proportions[0]),
            "participation_ratio": float(1.0 / np.sum(proportions ** 2))}


def diagnostic_windows(annotation: str | Path, contig: str, chromosome_length: int) -> list[dict]:
    """Read R7 gene features; use BED centers and exact, unclipped 16/64 kb spans."""
    annotation = Path(annotation)
    opener = gzip.open if annotation.suffix == ".gz" else open
    centers = {}
    accepted = {str(contig), f"Chr{contig}", f"chr{contig}"}
    with opener(annotation, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[0] not in accepted or fields[2] != "gene":
                continue
            attributes = dict(part.split("=", 1) for part in unquote(fields[8]).split(";") if "=" in part)
            identifiers = {value.split(".")[0] for key in ("ID", "Name", "Alias")
                           for value in attributes.get(key, "").split(",")}
            for name, gene_id in GENES.items():
                if gene_id in identifiers:
                    if name in centers:
                        raise ValueError(f"duplicate gene feature: {gene_id}")
                    centers[name] = (int(fields[3]) + int(fields[4])) // 2
    if set(centers) != set(GENES):
        raise ValueError(f"R7 annotation lacks gene features for {sorted(set(GENES) - set(centers))}")
    windows = []

    def add(window_id, center, extent, gene_id="", midpoint=None):
        start, end = center - extent, center + extent
        if not 0 <= start < end <= chromosome_length:
            raise ValueError(f"window {window_id} exceeds chromosome bounds; refusing to clip")
        windows.append({"window_id": window_id, "chrom": str(contig),
                        "start_bed": start, "end_bed": end, "center_0based": center,
                        "gene_id": gene_id, "gene_midpoint_1based": midpoint,
                        "one_sided_extent_bp": extent, "total_reference_span_bp": end - start})

    for name, midpoint in centers.items():
        for extent in (8000, 32000):
            add(f"{name}_plusminus_{extent}bp", midpoint - 1, extent, GENES[name], midpoint)
    add("control_3000000_3040000", 3020000, 20000)
    add("control_4500000_4540000", 4520000, 20000)
    return windows


def model_dtype(name: str, torch_module):
    aliases = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
    name = aliases.get(name, name)
    if name not in {"bfloat16", "float16", "float32"}:
        raise ValueError(f"unsupported model dtype: {name}")
    return getattr(torch_module, name)


class PooledLayerExtractor:
    """Hooks on decoder blocks, not hidden_states tuple indices/final layer norm."""

    def __init__(self, model, tokenizer, device, layers=LAYERS):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        blocks = model.model.layers
        self.layer_indices = tuple(layers)
        self.resolved_layers = tuple(layer if layer >= 0 else len(blocks) + layer for layer in layers)
        if (not self.resolved_layers or len(set(self.resolved_layers)) != len(layers)
                or any(index < 0 or index >= len(blocks) for index in self.resolved_layers)):
            raise ValueError(f"invalid selected layers {layers} for {len(blocks)} decoder blocks")
        self._pooled = {}
        self._handles = [blocks[index].register_forward_hook(self._hook(layer))
                         for layer, index in zip(layers, self.resolved_layers)]

    def _hook(self, layer):
        def capture(_module, _inputs, output):
            import torch

            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if hidden.ndim != 3 or hidden.shape[1] != self._sequence_length:
                raise AssertionError("decoder hidden length differs from nucleotide token length")
            # Accumulate in fp32 without retaining/copying a full fp32 hidden tensor.
            self._pooled[layer] = hidden.mean(dim=1, dtype=torch.float32).detach().cpu().numpy()
        return capture

    def embed_batch(self, sequences) -> dict[int, np.ndarray]:
        import torch

        if not sequences or any(not sequence for sequence in sequences):
            raise ValueError("cannot embed an empty sequence/batch")
        groups = {}
        for index, sequence in enumerate(sequences):
            groups.setdefault(len(sequence), []).append(index)
        result = {}
        try:
            # Equal-length groups need no padding; insertions may change lengths.
            for length, indices in groups.items():
                encoded = self.tokenizer([sequences[index] for index in indices],
                                         return_tensors="pt", add_special_tokens=False, padding=False)
                encoded.pop("token_type_ids", None)
                if tuple(encoded["input_ids"].shape) != (len(indices), length):
                    raise AssertionError("one base must equal one token (no special tokens)")
                if "attention_mask" in encoded and not bool(encoded["attention_mask"].all()):
                    raise AssertionError("unexpected padding/masked bases in equal-length group")
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                self._pooled.clear()
                self._sequence_length = length
                with torch.inference_mode():
                    # The decoder backbone avoids allocating unused vocabulary logits.
                    self.model.model(**encoded, use_cache=False, output_hidden_states=False,
                                     output_attentions=False, return_dict=True)
                if set(self._pooled) != set(self.layer_indices):
                    raise RuntimeError("not all selected decoder hooks fired")
                for layer, pooled in self._pooled.items():
                    if layer not in result:
                        result[layer] = np.empty((len(sequences), pooled.shape[1]), dtype=np.float32)
                    result[layer][indices] = pooled
        finally:
            self._pooled.clear()
        return result

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._pooled.clear()


def plot_metrics(rows, output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for window_id in dict.fromkeys(row["window_id"] for row in rows):
        selected = [row for row in rows if row["window_id"] == window_id]
        for axis, metric in zip(axes, ("top1_variance_ratio", "participation_ratio")):
            axis.plot([row["layer_index"] for row in selected], [row[metric] for row in selected],
                      marker="o", label=window_id)
            axis.set(xlabel="Decoder layer (negative index)", ylabel=metric)
    axes[-1].legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(SCRIPT_DIR.parents[1] / "wx_config.json"))
    parser.add_argument("--output-dir", help="default: config output.run_root/representation_diagnostics")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, help="sequences per forward; default: runtime.batch_size")
    parser.add_argument("--plot", action="store_true", help="also save layer_metrics.png")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    validate_config_values(cfg)
    batch_size = args.batch_size if args.batch_size is not None else int(cfg["runtime"]["batch_size"])
    if batch_size < 1:
        parser.error("--batch-size must be positive")
    output = (Path(args.output_dir).expanduser().resolve() if args.output_dir else
              resolve_path(cfg, cfg["output"]["run_root"]) / "representation_diagnostics")
    if (output / "manifest.json").exists():
        raise FileExistsError("diagnostic output exists; choose a new --output-dir")
    annotation = resolve_path(cfg, cfg["data"]["annotation_gff"])
    from validate_inputs import annotation_release
    annotation_release(annotation)
    windows = diagnostic_windows(annotation, str(cfg["chromosome"]["contig"]),
                                 int(cfg["chromosome"]["analysis_length"]))

    from vcf_scope import require_context_coverage
    require_context_coverage(cfg, [(w["start_bed"], w["end_bed"]) for w in windows])

    # Heavy/GPU and indexed-sequence dependencies are CLI-only, not helper imports.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sequence_builder import ConsensusSequenceBuilder

    runtime = cfg["runtime"]
    model_path = resolve_path(cfg, cfg["data"]["model"])
    common = {"trust_remote_code": True, "local_files_only": bool(runtime.get("local_files_only", True))}
    tokenizer = AutoTokenizer.from_pretrained(model_path, **common)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=model_dtype(runtime["torch_dtype"], torch),
        attn_implementation=runtime.get("attn_implementation", "sdpa"), **common,
    ).to(torch.device(args.device)).eval()
    extractor = PooledLayerExtractor(model, tokenizer, args.device)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"config": cfg["_config_path"], "annotation_gff": str(annotation),
                "reference_build": "OSA1/R7", "coordinates": "0-based-half-open BED",
                "window_center": "floor((GFF_start_1based + GFF_end_1based)/2) - 1",
                "pooling": "token mean per decoder block, then per-accession (F + RC)/2",
                "layer_indices": list(LAYERS), "resolved_layer_indices": list(extractor.resolved_layers),
                "embedding_axes": ["sample", "layer", "hidden"], "batch_size": batch_size,
                "torch_dtype": runtime["torch_dtype"], "device": args.device,
                "attn_implementation": runtime.get("attn_implementation", "sdpa"), "windows": windows,
                "config_snapshot": {k: v for k, v in cfg.items() if not k.startswith("_")}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rows = []
    try:
        with ConsensusSequenceBuilder(
            resolve_path(cfg, cfg["data"]["fasta"]), resolve_path(cfg, cfg["data"]["vcf"]),
            resolve_path(cfg, cfg["samples"]["phenotype"]), contig=str(cfg["chromosome"]["contig"]),
            sample_column=cfg["samples"]["sample_id_column"], trait_column=cfg["samples"]["trait_column"],
            expected_samples=int(cfg["samples"]["count"]),
            vcf_index_path=resolve_path(cfg, cfg["data"]["vcf_index"]) if cfg["data"].get("vcf_index") else None,
            coverage_manifest_path=resolve_path(cfg, cfg["data"]["vcf_coverage"]) if cfg["data"].get("vcf_scope") == "context-windows" else None,
        ) as builder:
            for window in windows:
                records = builder.build_window(window["start_bed"], window["end_bed"])
                sample_ids = np.asarray([record.sample_id for record in records], dtype="U")
                embeddings = paired_embeddings([record.sequence for record in records], extractor.embed_batch, batch_size)
                np.savez_compressed(output / f"{window['window_id']}.npz", sample_ids=sample_ids,
                                    layer_indices=np.asarray(LAYERS),
                                    embeddings=np.stack([embeddings[layer] for layer in LAYERS], axis=1))
                for layer, resolved in zip(LAYERS, extractor.resolved_layers):
                    rows.append({**window, "layer_index": layer, "resolved_layer_index": resolved,
                                 "n_samples": len(records), **representation_metrics(embeddings[layer])})
                print(f"{window['window_id']}: saved {len(records)} paired accession embeddings", flush=True)
    finally:
        extractor.close()
    with (output / "metrics.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.plot:
        plot_metrics(rows, output / "layer_metrics.png")


if __name__ == "__main__":
    main()
