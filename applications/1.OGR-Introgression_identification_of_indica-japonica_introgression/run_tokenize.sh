#!/usr/bin/env bash
set -e

export CONDA_ENV_NAME="env_introgression_analysis"

eval "$(conda shell.bash hook)"
conda activate ${CONDA_ENV_NAME}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

export DATASET_NAME="YF47_8k_8k"
export RUN_NAME="default"

export CONFIG_FILE="configs/config_tuning.yaml"
# 模式选择：train，eval，test，或组合
export SPLIT_MODE="train,eval,test"
python scripts/run_tokenize.py \
    --config "${CONFIG_FILE}" \
    --split-mode "${SPLIT_MODE}"