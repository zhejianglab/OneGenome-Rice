#!/usr/bin/env bash
set -e

export CONDA_ENV_NAME="env_introgression_analysis"

eval "$(conda shell.bash hook)"
conda activate ${CONDA_ENV_NAME}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

FASTA_PATH="${FASTA_PATH:-data_root/fasta_data}"
OUTPUT_DIR="${OUTPUT_DIR:-data_root/jsonl_data}"
SPLIT="${SPLIT:-test}"
WINDOW_SIZE="${WINDOW_SIZE:-8000}"
STEP_SIZE="${STEP_SIZE:-8000}"
MAX_LENGTH="${MAX_LENGTH:-8000}"
DATASET_NAME="${DATASET_NAME:-}"

# Sample labels are configured here and passed to the Python entry.
SAMPLE_LABELS="${SAMPLE_LABELS:-}"
if [[ -z "${SAMPLE_LABELS}" ]]; then
    SAMPLE_LABELS=$(cat <<'EOF'
{
  "YF47": {"variety": "jap", "label": [1, 0]},
}
EOF
)
fi

cmd=(
    python scripts/run_prepare_jsonl.py
    --fasta-path ${FASTA_PATH}
    --output-dir "${OUTPUT_DIR}"
    --split "${SPLIT}"
    --window-size "${WINDOW_SIZE}"
    --step-size "${STEP_SIZE}"
    --max-length "${MAX_LENGTH}"
    --sample-labels "${SAMPLE_LABELS}"
)
if [[ -n "${DATASET_NAME}" ]]; then
    cmd+=(--dataset-name "${DATASET_NAME}")
fi
"${cmd[@]}"
