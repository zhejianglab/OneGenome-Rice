#!/usr/bin/env bash
# run_predict.sh — Distributed inference for gene expression prediction
# Usage: chrs="Chr01 Chr02 ..." bash run_predict.sh
# Optional: source .env first to load environment variables
#source .env

# CUDA / NCCL environment settings for stable multi-GPU inference
export CUDA_DEVICE_MAX_CONNECTIONS=1   # Limit concurrent CUDA device connections
export NVTE_DEBUG=1                    # Enable NVIDIA Transformer Engine debug logging
export NVTE_DEBUG_LEVEL=2              # NVTE debug verbosity level
export NVTE_COMM_OVERLAP=0             # Disable communication overlap (deterministic)
export NCCL_P2P_DISABLE=1              # Disable NCCL peer-to-peer (avoid hangs on some systems)
export NCCL_P2P_DIRECT_DISABLE=1       # Disable NCCL direct P2P transfers

# Select GPUs for inference
export CUDA_VISIBLE_DEVICES=0,1

# Distributed launch configuration (single node, 2 processes)
DISTRIBUTED_ARGS=(
    --nnodes 1
    --nproc_per_node 2
    --node_rank 0
    --master_addr localhost
    --master_port 29501
)

# Predict on test set, one chromosome at a time
for chr in $chrs; do
  torchrun ${DISTRIBUTED_ARGS[@]} predict2.py \
    --model_path /mnt/rice/default/Workspace/xz/hf/rice_1B_stage2_8k_hf/ \
    --tokenizer_path /mnt/rice/default/Workspace/xz/hf/rice_1B_stage2_8k_hf/ \
    --ckpt_path /mnt/rice/default/Workspace/Rice-Genome/application/RNAseq/output/202604020731/checkpoint-23540/model.safetensors \
    --sequence_split_test data/indices/test_*_multitrack/sequence_split_train.csv \
    --index_stat_json data/indices/test_*_multitrack/index_stat.json \
    --bigWig_labels_meta data/indices/test_*_multitrack/bigWig_labels_meta.csv \
    --max_predict_samples 10000 \
    --output_base_dir outputs/0811_P11/$chr \
    --test_chromosomes $chr \
    --track_means 1.864 1.879 \
    --batch_size 3 \
    --num_workers 8 \
    --use_flash_attn
  echo "Finished chromosome: $chr"
done


