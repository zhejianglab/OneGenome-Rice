# Gene Expression Prediction of DNA Sequence

## 1. Overview
A central challenge in predictive genomics is linking static DNA sequence to dynamic, context-specific gene expression. This repository implements a scalable, multi-modal deep learning framework for single-nucleotide resolution RNA-seq prediction. Given a genomic DNA sequence window, the model learns to predict strand-specific transcriptional output by jointly modeling sequence context and regulatory signals.

The architecture leverages a pre-trained DNA foundation model as a sequence encoder, paired with a U-Net-style regression head designed for multi-track genomic signal prediction. The framework supports full-parameter fine-tuning, distributed data-parallel training, efficient inference, and multi-resolution evaluation, enabling downstream applications such as cis-regulatory variant effect prediction, allele-specific expression modeling, and transcriptome-informed breeding design.

## Technology stack
- **PyTorch** with **PyTorch Distributed (DDP)** and **NCCL** on CUDA for multi-GPU.
- **Hugging Face Transformers** (`Trainer`) for the training loop and integration with a frozen/unfrozen DNA LM.
- **Genomics I/O:** `pyBigWig`, `pyfaidx`; configs via **PyYAML**.

## 2. Data Preparation
The `data_prepare.sh` script orchestrates the full preprocessing pipeline:
- **Signal Normalization**: renormalizes raw BigWig tracks to a common scale using `renorm_bigwig.py`.
- **Window Tiling**: splits genomes into overlapping 32,768 bp windows (16,384 bp stride) using `sequence_split_and_meta_extract2.py`.
- **Metadata Generation**: creates `index_stat.json` (non-zero mean & track statistics) and `bigWig_labels_meta.csv` for strand-specific track mapping.
- **Chromosome Partitioning**: automatically separates training, validation, and test sets by accession/chromosome.

### Run
- The BigWig files need to be renamed as `tissue_species_1.bw`.
- Run `data_prepare.sh` first to generate training and validation datasets.

### Output directories
- `data/processed/renorm_bigwig_output/`: normalized BigWig files.
- `data/indices/{split}_multitrack/`: window indices, stats, and metadata CSVs.

## 3. Training
Training is executed via `run_train.sh`, which launches `train.py` using `torchrun` for Distributed Data Parallel (DDP) synchronization.

### Key Architectural & Optimization Details
- **Encoder**: pre-trained DNA language model (32k context) with only the final transformer block unfrozen by default.
- **Decoder**: U-Net-style encoder-decoder with configurable projection (1024), 4 downsampling blocks, and bottleneck dimension (1536).
- **Precision**: bfloat16 mixed precision + FlashAttention-2 for accelerated self-attention.
- **Optimizer**: Adafactor with cosine learning rate schedule (10% linear warmup), weight decay 0.01, and gradient clipping (`max_norm=1.0`).
- **Loss**: selectable across `mse`, `poisson`, `tweedie`, or `poisson-multinomial` (default: `mse`).
- **Logging**: real-time metrics via Weights & Biases and structured JSONL logs; per-track loss aggregation handled by `CustomTrainer`.

### Key arguments passed to `train.py`
| Argument | Description |
|---|---|
| `--model_path` / `--tokenizer_dir` | Path to pre-trained foundation model |
| `--sequence_split_train_multi` | Window index CSVs for training |
| `--index_stat_multi_json` | Corresponding `index_stat.json` paths |
| `--train_chromosomes` / `--val_chromosomes` | Chromosome lists for train/val splits |
| `--output_base_dir` | Checkpoint & log output directory |
| `--lr`, `--batch_size_per_device`, `--num_train_epochs` | Optimization hyperparameters |
| `--use_flash_attn`, `--use_wandb` | Enable acceleration & experiment tracking |

## 4. Inference
Inference is handled by `predict2.py`, launched via `run_predict.sh` (set the chromosome list via the `chrs` environment variable, e.g. `chrs="Chr01 Chr02" bash run_predict.sh`). It runs distributed sliding-window inference over held-out chromosomes and writes per-biosample/per-modality prediction CSVs containing per-window predicted and true expression arrays.

> **Note**: `--track_means` overrides the per-track non-zero means stored in `index_stat.json` and must match the `--nonzero_means` used during training.

### Key inference arguments
| Argument | Description |
|---|---|
| `--model_path` / `--tokenizer_path` | Path to the pre-trained foundation model & tokenizer |
| `--ckpt_path` | Path to fine-tuned `.safetensors` checkpoint |
| `--sequence_split_test` | Test set window index CSV |
| `--index_stat_json` | Training statistics JSON (`index_stat.json`) |
| `--test_chromosomes` | Chromosomes to evaluate |
| `--track_means` | Per-track means (must match training `--nonzero_means`) |
| `--output_base_dir` | Prediction output directory |
| `--max_predict_samples` | Optional cap on the number of predicted windows (debugging) |
| `--batch_size`, `--num_workers` | Inference throughput settings |

## 5. Evaluation
The `evaluation/` directory contains a two-step evaluation pipeline that converts raw prediction CSVs into multi-resolution metrics and baseline comparisons.

### Step 1 - Multi-resolution metrics (`run_evaluation.py`)
```bash
python evaluation/run_evaluation.py --config evaluation/config.yaml
```
The YAML config defines one task per variety/biosample: prediction CSVs (per chromosome), gene annotation (GFF3), data split (`train`/`test`), and strand handling (`total`/`plus`/`minus`). Metrics are computed at multiple resolutions:
- **bp / bp_gene**: base-pair level, over all bases / only bases inside gene regions.
- **window**: each prediction window evaluated independently.
- **gene / exon**: window predictions aggregated onto annotated features (overlap-averaged), including expression-bucket-stratified and delta (differential expression) metrics.

Outputs (written to `config.output_dir`):
| File | Description |
|---|---|
| `00_main_summary.csv` | Main summary table per sample/chromosome/resolution |
| `00_window_level.csv` | Per-window metrics |
| `00_gene_level.csv` | Per-gene/exon metrics (input for Step 2) |
| `00_cross_variety_delta_summary.csv` | Pairwise cross-variety differential-expression accuracy |
| `08_run_manifest.csv` | Run manifest (per-task status) |

### Step 2 - Mean baseline comparison (`mean_vs_model_pcc.py`)
Compares the model prediction on a held-out variety against a simple baseline (the mean true expression of the training varieties) over shared genes, on Top-N most-variable-gene subsets and all shared genes, in both log1p and raw space:
```bash
python evaluation/mean_vs_model_pcc.py -i 00_gene_level.csv -n 50 100 500 \
    --helpers <var1> <var2> <var3> <var4> --target <held-out-variety> -o summary.csv
```

> **Note**: paths inside `evaluation/config.yaml` and `evaluation/RUN.sh` are workspace-specific; replace them with your own paths before running.

## 6. Visualization
Use `src/viewer.py` to plot predicted vs. observed tracks, compare reference vs. mutant sequences, or generate publication-ready genomic browser-style figures. `TAC1_inference.ipynb` demonstrates reference-vs-alternate allele inference for a candidate mutation.

## 7. File Structure
```text
+-- data_prepare.sh        # End-to-end data preprocessing & window indexing
+-- train.py               # Core training script with DDP & custom Trainer
+-- predict2.py            # Distributed inference for chromosome/window-level prediction
+-- run_train.sh           # Shell wrapper for distributed training launch
+-- run_predict.sh         # Shell wrapper for distributed inference launch
+-- TAC1_inference.ipynb   # Reference vs. mutant allele inference demo notebook
+-- requirements.txt       # Python dependencies
+-- README.md              # This file
+-- evaluation/            # Evaluation pipeline
|   +-- run_evaluation.py  # Multi-resolution metrics (bp/window/gene/exon + delta)
|   +-- config.yaml        # Evaluation task configuration (YAML)
|   +-- mean_vs_model_pcc.py # Mean-baseline vs. model comparison on shared genes
|   +-- RUN.sh             # Example end-to-end evaluation commands
+-- scripts/               # Data preprocessing & index generation utilities
\--- src/                   # Core modules
    +-- model2.py          # GenOmics architecture (DNA encoder + U-Net decoder)
    +-- trainer.py         # Custom Trainer (DDP sync, per-head loss, collation)
    +-- dataset.py         # Multi-track BigWig/FASTA dataset & collate functions
    +-- metrics.py         # Pearson/Spearman/R2 evaluation utilities
    +-- viewer.py          # Prediction visualization & track comparison tools
    \--- util.py            # DDP setup, logging, distributed synchronization
```

## 8. Environment Setup
We recommend using a clean Conda environment with CUDA 12.1+ and PyTorch 2.0+ to leverage `bfloat16` mixed precision and FlashAttention-2:

```bash
conda create -n ogr_expr python=3.10 -y
conda activate ogr_expr
pip install -r requirements.txt
```
