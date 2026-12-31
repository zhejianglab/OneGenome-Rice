#!/usr/bin/env bash
set -e

export CONDA_ENV_NAME="env_introgression_analysis"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

eval "$(conda shell.bash hook)"
conda activate ${CONDA_ENV_NAME}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

TSV_PATH="data_root/output_data/rice_1B_stage2_8k_hf/YF47_8k_8k/test_run_20260729-151200/metrics/inference_results_20260729-151200.tsv"
JSONL_PATH="data_root/jsonl_data/YF47_8k_8k/test.jsonl"
OUT_DIR="data_root/output_data/rice_1B_stage2_8k_hf/YF47_8k_8k/test_run_20260729-151200/metrics"

[[ -f "${TSV_PATH}" ]] || { echo "missing inference tsv: ${TSV_PATH}" >&2; exit 1; }
[[ -f "${JSONL_PATH}" ]] || { echo "missing jsonl: ${JSONL_PATH}" >&2; exit 1; }

python scripts/run_integrate_results.py \
    --config configs/config_tuning.yaml \
    --tsv "${TSV_PATH}" \
    --jsonl "${JSONL_PATH}" \
    --output-dir "${OUT_DIR}"
