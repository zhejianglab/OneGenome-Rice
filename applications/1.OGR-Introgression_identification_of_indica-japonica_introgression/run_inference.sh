#!/usr/bin/env bash
set -e

export CONDA_ENV_NAME="env_introgression_analysis"

eval "$(conda shell.bash hook)"
conda activate ${CONDA_ENV_NAME}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"


export DATASET_NAME="YF47_8k_8k"
export RUN_NAME="test_run_$(date +%Y%m%d_%H%M%S)"

export CONFIG_FILE="configs/config_tuning.yaml"
export CHECKPOINT_DIR="data_root/model_data/checkpoint-18700"

# export CUDA_VISIBLE_DEVICES="0"
# 使用单卡推理
# python scripts/run_inference.py \
#     --config ${CONFIG_FILE} \
#     --checkpoint ${CHECKPOINT_DIR}

# 使用accelerate.launch进行多卡推理
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
accelerate launch --num_processes=8 scripts/run_inference.py \
    --config ${CONFIG_FILE} \
    --checkpoint ${CHECKPOINT_DIR}