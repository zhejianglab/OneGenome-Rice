#!/usr/bin/env bash
# RUN.sh — Evaluation entry points
#
# Step 1: main evaluation — computes window/gene/track-level metrics from
#         prediction CSVs, writes summary CSVs to config.output_dir.
#
# Step 2: baseline comparison — mean-of-4-training-varieties baseline vs.
#         the model prediction on the target variety, over the most
#         variable shared genes (Top-N subsets).
#
# Step 1: main evaluation (run_evaluation.py with YAML config)
/mnt/rice/default/Workspace/xuxiaolong/mamba/envs/model_env/bin/python \
/mnt/rice/default/Workspace/yangdong/ai4research/ft-rice/scripts/evaluation3/run_evaluation.py \
--config /mnt/rice/default/Workspace/yangdong/gene_expression_prediction/answer/metrices/RNA-seq_CSQ2/config.yaml


# Step 2: Mean baseline (average of 4 training varieties) vs OGR model prediction
# for Xiushui134. Data: RNA-seq_CSQ2
# (train: Huanghuazhan/IAC25/Wuyungeng/Zhongzao35, test: Xiushui134)
python mean_vs_model_pcc.py -i /path/to/00_gene_level.csv -n 50 100 500 -o summary.csv
/root/miniconda3/envs/vllm/bin/python \
/mnt/rice/default/Workspace/OneGenome-Rice/applications/3.OGR-Prediction_gene_expression_prediction_of_DNA_sequence/evaluation/mean_vs_model_pcc.py \
    -i /mnt/plant/rice/yangdong/gene_expression_prediction/gene_expression_prediction/answer/metrices/RNA-seq_CSQ2/00_gene_level.csv \
    --helpers Huanghuazhan IAC25 Wuyungeng Zhongzao35 \
    --target Xiushui134 \
    -n 50 100 500 \
    -o /mnt/rice/default/Workspace/OneGenome-Rice/applications/3.OGR-Prediction_gene_expression_prediction_of_DNA_sequence/evaluation/mean_vs_model_pcc_summary.csv