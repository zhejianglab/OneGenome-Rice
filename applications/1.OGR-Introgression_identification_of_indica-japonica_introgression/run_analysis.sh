#!/usr/bin/env bash
set -e

export CONDA_ENV_NAME="env_introgression_analysis"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

eval "$(conda shell.bash hook)"
conda activate ${CONDA_ENV_NAME}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

INPUT_TSV="data_root/output_data/rice_1B_stage2_8k_hf/YF47_8k_8k/test_run_20260729-151200/metrics/inference_labels.bed.tsv"
FASTA_FILE="data_root/fasta_data/YF47/YF47_GWHBKAR00000000.genome.fasta"

[[ -f "${INPUT_TSV}" ]] || { echo "missing input tsv: ${INPUT_TSV}" >&2; exit 1; }
[[ -f "${FASTA_FILE}" ]] || { echo "missing fasta: ${FASTA_FILE}" >&2; exit 1; }

OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "${INPUT_TSV}")/introgression_analysis_dual_256k_64k_8k_top_k_10}"
mkdir -p "${OUTPUT_DIR}"

ANNOTATION_GFF="${ANNOTATION_GFF:-data_root/annotation_data/chalk5.yf47.gff}"

python scripts/run_analysis.py \
    --config configs/config_tuning.yaml \
    --input-tsv "${INPUT_TSV}" \
    --output-dir "${OUTPUT_DIR}" \
    --fasta "${FASTA_FILE}" \
    --annotation-gff "${ANNOTATION_GFF}"
