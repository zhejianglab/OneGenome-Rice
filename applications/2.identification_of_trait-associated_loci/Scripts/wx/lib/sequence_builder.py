"""Window-local sample consensus construction with reference-coordinate maps.

The implementation intentionally preserves the consensus policy used by the older
0420 workflow, but makes every ambiguous case explicit. FASTA access is via pysam;
indexed VCF interval access is via cyvcf2. No chromosome-sized sequence is loaded.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class SampleInfo:
    sample_id: str
    label: Any
    vcf_index: int


@dataclass
class SequenceRecord:
    sample_id: str
    label: Any
    sequence: str
    positions: np.ndarray  # one-based reference coordinate per nucleotide token

    @property
    def reverse_sequence(self) -> str:
        return reverse_complement(self.sequence)

    @property
    def reverse_positions(self) -> np.ndarray:
        return self.positions[::-1].copy()


def reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def classify_variant(ref: str, alt: str) -> str:
    ref, alt = str(ref).upper(), str(alt).upper()
    if len(ref) == len(alt) == 1:
        return "SNP"
    if len(ref) < len(alt):
        return "INS"
    if len(ref) > len(alt):
        return "DEL"
    return "COMPLEX"


def encode_label(value: str) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return int(number) if number.is_integer() else number


def apply_variants_with_positions(
    reference: str,
    start_1based: int,
    variants: Sequence[Tuple[int, str, str, str]],
) -> Tuple[str, np.ndarray]:
    """Apply explicit legacy consensus variants.

    ``variants`` contains (zero-based window offset, kind, REF, ALT). Inserted
    bases map to the VCF anchor coordinate. Deletions do not shorten the sequence:
    the anchor is retained and the remaining REF span is masked with N. Equal-length
    complex alleles use the ALT anchor and mask the rest of REF, matching 0420.
    """
    sequence = list(reference.upper())
    positions = list(range(start_1based, start_1based + len(reference)))

    for offset, kind, ref, alt in sorted(variants, key=lambda item: item[0], reverse=True):
        if offset < 0 or offset >= len(reference):
            continue
        ref, alt = str(ref).upper(), str(alt).upper()
        anchor = start_1based + offset
        if kind == "SNP":
            sequence[offset] = alt
        elif kind == "INS":
            sequence[offset] = alt[0] if alt else "N"
            inserted = alt[1:]
            sequence[offset + 1:offset + 1] = list(inserted)
            positions[offset + 1:offset + 1] = [anchor] * len(inserted)
        elif kind in {"DEL", "COMPLEX"}:
            sequence[offset] = alt[0] if alt else "N"
            for delta in range(1, len(ref)):
                # Positions outside the BED interval are never materialized.
                if offset + delta < len(sequence):
                    sequence[offset + delta] = "N"
        else:
            raise ValueError(f"unknown variant kind: {kind}")
    return "".join(sequence), np.asarray(positions, dtype=np.int64)


def read_phenotypes(path: str | Path, sample_column: str, trait_column: str) -> List[Tuple[str, Any]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or sample_column not in reader.fieldnames or trait_column not in reader.fieldnames:
            raise ValueError(f"phenotype must contain {sample_column!r} and {trait_column!r}")
        rows = []
        seen = set()
        for line_no, row in enumerate(reader, 2):
            sample_id = (row.get(sample_column) or "").strip()
            trait = (row.get(trait_column) or "").strip()
            if not sample_id or not trait:
                continue
            if sample_id in seen:
                raise ValueError(f"duplicate phenotype sample {sample_id!r} at line {line_no}")
            seen.add(sample_id)
            rows.append((sample_id, encode_label(trait)))
    return rows


class ConsensusSequenceBuilder:
    """Persistent indexed FASTA/VCF reader for repeated window construction."""

    def __init__(
        self,
        fasta_path: str | Path,
        vcf_path: str | Path,
        phenotype_path: str | Path,
        contig: str = "6",
        sample_column: str = "SampleID",
        trait_column: str = "Trait",
        expected_samples: int = 200,
        vcf_index_path: str | Path | None = None,
        coverage_manifest_path: str | Path | None = None,
    ) -> None:
        import pysam
        try:
            from cyvcf2 import VCF
        except ImportError as exc:
            raise RuntimeError("cyvcf2 is required for indexed VCF window access") from exc

        self.contig = str(contig)
        self.coverage_intervals = None
        if coverage_manifest_path is not None:
            meta = json.loads(Path(coverage_manifest_path).read_text())
            if meta.get('contig') != self.contig:
                raise ValueError('VCF coverage contig mismatch')
            self.coverage_intervals = meta['coverage_bed']
        self.fasta = pysam.FastaFile(str(fasta_path))
        self.vcf = VCF(str(vcf_path))
        if vcf_index_path is not None:
            self.vcf.set_index(str(vcf_index_path))
        all_vcf_samples = set(self.vcf.samples)
        phenotype = read_phenotypes(phenotype_path, sample_column, trait_column)
        missing = [sample_id for sample_id, _ in phenotype if sample_id not in all_vcf_samples]
        if missing:
            raise ValueError(f"{len(missing)} phenotype samples are absent from VCF; first={missing[0]}")
        if len(phenotype) != expected_samples:
            raise ValueError(f"expected {expected_samples} matched samples, found {len(phenotype)}")
        selected_ids = [sample_id for sample_id, _ in phenotype]
        # Restrict genotype decoding to the requested cohort. The previous whole-VCF
        # index lookup decoded 2,108 genotypes at every variant even though only
        # 200 were used. cyvcf2 preserves the supplied order after set_samples().
        if hasattr(self.vcf, "set_samples"):
            self.vcf.set_samples(selected_ids)
            selected_index = {sample_id: index for index, sample_id in enumerate(self.vcf.samples)}
        else:  # lightweight test doubles may not implement set_samples
            selected_index = {sample_id: index for index, sample_id in enumerate(self.vcf.samples)}
        self.samples = [SampleInfo(sample_id, label, selected_index[sample_id]) for sample_id, label in phenotype]

    @property
    def sample_ids(self) -> np.ndarray:
        return np.asarray([sample.sample_id for sample in self.samples], dtype="U")

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([sample.label for sample in self.samples])

    def close(self) -> None:
        self.fasta.close()
        self.vcf.close()

    def __enter__(self) -> "ConsensusSequenceBuilder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _chosen_allele(variant: object, genotype: Sequence[int]) -> Tuple[str, str] | None:
        allele1, allele2 = int(genotype[0]), int(genotype[1])
        ref = str(variant.REF).upper()
        if allele1 < 0 or allele2 < 0:
            return "COMPLEX", "N" * len(ref)
        if allele1 == allele2 == 0:
            return None
        if allele1 == 0:
            allele_index = allele2
        elif allele2 == 0:
            allele_index = allele1
        else:
            allele_index = max(allele1, allele2)
        if allele_index <= 0 or allele_index - 1 >= len(variant.ALT):
            return "COMPLEX", "N" * len(ref)
        alt = str(variant.ALT[allele_index - 1]).upper()
        if alt in {"DEL", "<DEL>", "*", "."} or alt.startswith("<"):
            return "DEL", "N" * len(ref)
        return classify_variant(ref, alt), alt

    def build_window(self, start: int, end: int) -> List[SequenceRecord]:
        """Build all samples for BED interval [start, end), including invariants."""
        if start < 0 or end <= start:
            raise ValueError(f"invalid BED interval [{start}, {end})")
        if self.coverage_intervals is not None and not any(a <= start and end <= b for a, b in self.coverage_intervals):
            raise ValueError(f'window [{start}, {end}) lies outside declared VCF context coverage; use a wider verified subset or the full source VCF')
        reference = self.fasta.fetch(self.contig, start, end).upper()
        if len(reference) != end - start:
            raise ValueError(f"FASTA returned {len(reference)} bp for requested {end - start} bp")

        variants = []
        region = f"{self.contig}:{start + 1}-{end}"
        for variant in self.vcf(region):
            if start + 1 <= int(variant.POS) <= end:
                variants.append(variant)

        per_sample: List[List[Tuple[int, str, str, str]]] = [[] for _ in self.samples]
        for variant in variants:
            genotypes = variant.genotypes
            for sample_number, sample in enumerate(self.samples):
                chosen = self._chosen_allele(variant, genotypes[sample.vcf_index])
                if chosen is None:
                    continue
                kind, alt = chosen
                per_sample[sample_number].append((int(variant.POS) - (start + 1), kind, str(variant.REF), alt))

        records = []
        for sample, sample_variants in zip(self.samples, per_sample):
            sequence, positions = apply_variants_with_positions(reference, start + 1, sample_variants)
            records.append(SequenceRecord(sample.sample_id, sample.label, sequence, positions))
        # Deliberately return all reference records when variants == []; invariant
        # windows are valid model inputs rather than missing work units.
        return records
