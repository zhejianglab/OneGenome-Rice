# OGR-Introgression: Identification of *indica*-*japonica* Introgression

## 1. Overview

This case aims to exploit the capacity of the OGR foundation model for fine-scale inference of subspecies origin across the rice genome, enabling the identification of introgression between *indica* (*Oryza sativa* subsp. *indica*) and *japonica* (*Oryza sativa* subsp. *japonica*). Current phylogenetic methods and SNP-based population comparison analysis are often dependent on reference genomes. They are not readily scalable to newly introduced samples without reconstructing population comparison frameworks, and may be biased in genomic regions with low sequence diversity. So we proposed a framework based on OGR that operates directly on genome assemblies for fine-scale and robust detection of *indica*-*japonica* introgression.

## 2. Method

Based on the sequence representation capabilities of the OGR foundation model, this study constructs a prediction framework that maps genomic sequences to subpopulation origin probabilities, thereby enabling the inference of ancestry introgression between *indica* and *japonica*. The overall workflow is described below:

![Overall framework and workflow](images/Introgression_Framework.png)

### 2.1 Data preparation

- 25 *indica* and 25 temperate *japonica* accessions from the 3KRGP collection.
- Within each subspecies: 15 training, 5 validation, 5 test.
- Training windows: raw sequences trimmed of trailing `N`, 8,000 bp windows, 7,000 bp stride.
- High-differentiation validation/test windows: BLAST-selected high-differentiation regions from an FST > 0.95 reference set.
- Whole-genome validation windows: whole-genome windows with 8,000 bp window and 8,000 bp stride.
- YF47 analysis: whole-genome windows with 8,000 bp window and 8,000 bp stride.

Each subspecies has 15 training, 5 validation, and 5 test samples. The full sample list is shown below.

| Sample Name            | ID_3K | Region | Subpop                | Set            |
| :--------------------- | :---- | :----- | :-------------------- | :------------- |
| Funingzipigengzi       | B067  | China  | *Indica*            | Train Set      |
| Jinbaoyin              | B075  | China  | *Indica*            | Train Set      |
| Minbeiwanxian          | B076  | China  | *Indica*            | Train Set      |
| Esiniu                 | B079  | China  | *Indica*            | Train Set      |
| Xugunuo                | B085  | China  | *Indica*            | Train Set      |
| San**Qishiluo          | B088  | China  | *Indica*            | Train Set      |
| Qitougu                | B093  | China  | *Indica*            | Train Set      |
| Xianggu                | B108  | China  | *Indica*            | Train Set      |
| Xiaobaimi              | B132  | China  | *Indica*            | Train Set      |
| Honggenghangu3         | B135  | China  | *Indica*            | Train Set      |
| Jiefangxian            | B198  | China  | *Indica*            | Train Set      |
| Biwusheng              | B203  | China  | *Indica*            | Train Set      |
| Xuanenchangtanqingzhan | B214  | China  | *Indica*            | Train Set      |
| Menjiagao 1            | B227  | China  | *Indica*            | Train Set      |
| Laozaogu               | B246  | China  | *Indica*            | Train Set      |
| Heidu 4                | B081  | China  | *Indica*            | Validation Set |
| Mowangguneiza          | B095  | China  | *Indica*            | Validation Set |
| Aizizhan               | B131  | China  | *Indica*            | Validation Set |
| Lucaihao               | B208  | China  | *Indica*            | Validation Set |
| Xiangdao               | B244  | China  | *Indica*            | Validation Set |
| Qiuqianbai             | B072  | China  | *Indica*            | Test Set       |
| Jinxibai2              | B073  | China  | *Indica*            | Test Set       |
| Hanmadao4              | B216  | China  | *Indica*            | Test Set       |
| Honggu                 | B217  | China  | *Indica*            | Test Set       |
| Menjiading 2           | B229  | China  | *Indica*            | Test Set       |
| Sansuijin              | B002  | China  | Temperate *japonica* | Train Set      |
| Zaoshengbai            | B003  | China  | Temperate *japonica* | Train Set      |
| Gongchengxiang         | B045  | Japan  | Temperate *japonica* | Train Set      |
| Laoguangtou 83         | B070  | China  | Temperate *japonica* | Train Set      |
| Zimangfeie             | B111  | China  | Temperate *japonica* | Train Set      |
| Lengshuinuo            | B148  | China  | Temperate *japonica* | Train Set      |
| Yelicanghua            | B161  | China  | Temperate *japonica* | Train Set      |
| Baigedao               | B162  | China  | Temperate *japonica* | Train Set      |
| Zhuyuan                | B168  | Japan  | Temperate *japonica* | Train Set      |
| Hongmisandan           | B199  | China  | Temperate *japonica* | Train Set      |
| Longhuamaohu           | B204  | China  | Temperate *japonica* | Train Set      |
| Cunsanli               | B205  | China  | Temperate *japonica* | Train Set      |
| Cungunuo               | B223  | China  | Temperate *japonica* | Train Set      |
| Heimangdao             | B226  | China  | Temperate *japonica* | Train Set      |
| Haobayong 1            | B228  | China  | Temperate *japonica* | Train Set      |
| Wanshi                 | B005  | Japan  | Temperate *japonica* | Test Set       |
| Qiutianxiaoting        | B046  | Japan  | Temperate *japonica* | Test Set       |
| Yuyannuo               | B136  | China  | Temperate *japonica* | Test Set       |
| Ailuyu                 | B169  | Japan  | Temperate *japonica* | Test Set       |
| Chimao                 | B182  | Japan  | Temperate *japonica* | Test Set       |
| Heibiao                | B001  | China  | Temperate *japonica* | Validation Set |
| Dandongludao           | B069  | China  | Temperate *japonica* | Validation Set |
| Muxiqiu                | B071  | China  | Temperate *japonica* | Validation Set |
| Laohongdao             | B103  | China  | Temperate *japonica* | Validation Set |
| Qingnuo Kyohatamochi   | B183  | Japan  | Temperate *japonica* | Validation Set |

### 2.2 Model architecture

- Backbone: the pretrained rice OGR model (1.25B parameters, 8 kb context).
- Fine-tuning: LoRA on attention `q_proj` and `v_proj` (rank = 16, alpha = 32, dropout = 0.1).
- Pooling: masked mean pooling over token outputs.
- Projection head: a two-layer MLP from 1024 to 512 to 128.
- Classification head: output logits, converted to probabilities for [$P_{\textit{japonica}}$, $P_{\textit{indica}}$] via Sigmoid.

### 2.3 Loss

- Joint objective: `L = (1 - lambda) * L_cls + lambda * L_con`
- `L_cls`: BCEWithLogitsLoss classification loss.
- `L_con`: supervised contrastive loss for tighter intra-class and wider inter-class separation.
- `lambda`: 0.1.

### 2.4 Training setup

- Optimizer: AdamW.
- Learning rate: 1e-5.
- Weight decay: 0.01.
- Scheduler: cosine decay with 5% warmup.
- Batch size: 4; gradient accumulation: 8.
- Supports DDP/NCCL and FP16 mixed precision.

### 2.5 Evaluation Rules

- *`japonica`* if $P_{\textit{japonica}} >= ε_{\textit{japonica}}$ and $P_{\textit{indica}} < ε_{\textit{indica}}$.
- *`indica`* if $P_{\textit{indica}} >= ε_{\textit{indica}}$ and $P_{\textit{japonica}} < ε_{\textit{japonica}}$.
- Otherwise, mark as uncertain.

## 3. Results

### 3.1 Model Evaluation

Model performance was evaluated on the highly differentiated test set. Classification performance was assessed using the area under the curve (AUC) and accuracy (ACC), which together provide a comprehensive measure of the model’s ability to distinguish between *indica* and *japonica* ancestry. A classification threshold of $ε_{\textit{japonica}} = ε_{\textit{indica}} = 0.5$ was used for prediction.


| **DataSet** | **ACC** | **AUC** |
| :---------------: | :-----------: | :-----------: |
|     Test Set     |    0.7895    |    0.8644    |

### 3.2 Case Study

We used the genome-wide validation set to determine the thresholds for regional ancestry assignment. Specifically, predictions from the 8-kb windows were aggregated using 256,000-bp (256-kb) windows with a 64,000-bp (64-kb) step size, and a Top-10 strategy was used to calculate the aggregated ancestry probability for each 256-kb region. Based on the resulting region-level probabilities from the genome-wide validation set, we performed ROC and precision–recall (PR) analyses separately for \(P_{\mathrm{japonica}}\) and \(P_{\mathrm{indica}}\), followed by a joint search over candidate threshold pairs. The final regional ancestry-assignment thresholds were determined by maximizing the macro-averaged Youden index. At the 256-kb resolution, the optimal thresholds for \(P_{\mathrm{japonica}}\) and \(P_{\mathrm{indica}}\) were \(\varepsilon_{\mathrm{japonica}}=0.55519\) and \(\varepsilon_{\mathrm{indica}}=0.53473\), respectively.

We applied this framework to analyze *indica* introgression in Yanfeng 47 (YF47), an elite *japonica* cultivar with a history of inter-subspecific hybridization. The YF47 genome was analyzed using the same 256-kb/64-kb Top-10 regional aggregation procedure used for the genome-wide validation set, and the thresholds determined from the validation set were fixed and applied to the aggregated ancestry probabilities. This analysis identified multiple putative *indica* introgression regions across the YF47 genome (Fig. B).

To further validate the predicted introgression regions, we performed independent sequence- and SNP-based analyses. For the *Chalk5* region, we extracted the genomic sequence encompassing the *Chalk5* coding sequence (CDS) and 2,000-bp flanking sequences on both sides, and constructed a maximum-likelihood phylogenetic tree using YF47 together with representative *indica* and *japonica* samples. The results showed clear phylogenetic differentiation between *indica*- and *japonica*-derived *Chalk5* haplotypes, with the YF47 *Chalk5* haplotype clustering clearly with the *indica* group rather than with the *japonica* samples (Fig. C). This independent sequence-based phylogenetic analysis further supports the *indica* origin of the *Chalk5* region and provides independent validation of the corresponding ancestry signal detected by OGR-Introgression.


![Case study illustration (e.g. YF47)](images/Elite_Japonica_Cultivar_YF47_Introgression.png)

## 4. Project structure

```
1.identification_of_indica-japonica_introgression/
├── configs/
│   └── config_tuning.yaml      # Default LoRA fine-tuning config
├── models/
│   └── model.py                # FullModel and related definitions
├── rice_datasets/
│   ├── dataset.py              # RiceDataset implementation
│   └── arrow_cache.py          # Arrow token cache builder/loader
├── trainer/
│   └── trainer.py              # ContrastiveTrainer with joint loss
├── utils/
│   ├── trainer_utils.py        # SupConLoss, metrics, checkpoint utilities
│   ├── inference_export.py     # Logits to jap/ind probabilities
│   ├── merge_jsonl_labels.py   # Merge probabilities with JSONL coordinates
│   └── utils.py
├── scripts/
│   ├── run_prepare_jsonl.py    # FASTA sliding-window JSONL builder
│   ├── run_tokenize.py         # Arrow cache preprocessing
│   ├── run_train.py            # Training entry point
│   ├── run_inference.py        # Inference entry point
│   ├── run_integrate_results.py  # Probability export and coordinate merge
│   └── run_analysis.py         # Regional aggregation and genome plots
├── notebooks/
│   └── run_post_inference_analysis.ipynb
├── data_root/
│   ├── fasta_data/             # Genome FASTA inputs
│   ├── jsonl_data/             # Window JSONL and datasets_info.yaml
│   ├── tokenize_data/          # Arrow token caches
│   ├── annotation_data/        # Optional GFF for gene tracks
│   ├── model_data/             # Pretrained OGR weights and checkpoints
│   └── output_data/            # Training, inference, and analysis outputs
├── run_prepare_jsonl.sh
├── run_tokenize.sh
├── run_train.sh
├── run_inference.sh
├── run_integrate_results.sh
├── run_analysis.sh
├── create_env.sh
└── requirements.txt
```

## 5. Environment setup

### Quick install

```bash
bash create_env.sh
conda activate env_introgression_analysis
```

Or manually:

```bash
conda create -n env_introgression_analysis python=3.11 -y
conda activate env_introgression_analysis
pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Data preparation

### Directory layout

Default data lives under `data_root/`. The JSONL directory configured by `data.data_dir` should contain:

```
{data_dir}/
├── datasets_info.yaml
└── {dataset_name}/
    ├── train.jsonl
    ├── eval.jsonl
    └── test.jsonl
```

Genome FASTA files are expected under `data_root/fasta_data/{sample}/`. Compressed FASTA (`.fa.gz` / `.fasta.gz`) and genome `tar.gz` archives are decompressed automatically. Optional gene annotation GFF files can be placed in `data_root/annotation_data/`.

### Prepare JSONL from FASTA

```bash
bash run_prepare_jsonl.sh
```

Or:

```bash
python scripts/run_prepare_jsonl.py \
  --fasta-path data_root/fasta_data \
  --output-dir data_root/jsonl_data \
  --split test \
  --window-size 8000 \
  --step-size 8000 \
  --sample-labels '{"YF47": {"variety": "jap", "label": [1, 0]}}'
```

Each chromosome is trimmed of trailing `N` and split into sliding windows. Without `--dataset-name`, one dataset folder is written per sample (`{sample}_{window}k_{step}k`). The script also updates `datasets_info.yaml`.

### JSONL format

Each line should be a JSON object with a sequence field and a label field configured in `datasets_info.yaml`.

JSONL example per line:

```json
{"sequence": "ATCGATCG...", "label": [1, 0]}
```

Prepared windows also store coordinates used later for introgression mapping:

```json
{"id": 0, "sequence": "ATCGATCG...", "label": [1, 0], "variety": "jap", "sample": "YF47", "seq_id": "Chr01", "start": 0, "end": 8000}
```

## 7. Configuration

Config files are YAML and support `${ENV_VAR}` expansion. The default config is `configs/config_tuning.yaml`.

Key config sections:

- `model`: pretrained model path and pooling settings.
- `lora`: LoRA fine-tuning parameters.
- `data`: dataset path, dataset name, and split names.
- `tokenizer`: Arrow cache settings.
- `train`: learning rate, batch size, scheduler, and contrastive weight.
- `projection`: projection head dimensions.
- `task`: task type and label count.
- `integrate.thresholds`: regional assignment thresholds `[ε_japonica, ε_indica]`.
- `analysis`: 256 kb window, 64 kb step, 8 kb segment, and Top-10 aggregation.

Example config snippet:

```yaml
lora:
  use_lora: true
  r: 16
  alpha: 32
  dropout: 0.1
  target_modules: [q_proj, v_proj]
tokenizer:
  use_arrow_token_cache: true
  tokenize_dir: "data_root/tokenize_data"
train:
  batch_size: 4
  gradient_accumulation_steps: 8
  lr: 1e-5
  weight_decay: 0.01
  lr_scheduler_type: cosine
  warmup_ratio: 0.05
  lambda_contrastive: 0.1
  fp16: true
projection:
  dims: [1024, 512, 128]
integrate:
  thresholds: [0.55519, 0.53473]
analysis:
  window_size: 256000
  window_step: 64000
  segment_size: 8000
  top_k: 10
```

## 8. Usage

Before running, set required environment variables:

```bash
export DATASET_NAME="your_dataset_name"
export RUN_NAME="experiment_name"
```

The YF47 case uses `DATASET_NAME=YF47_8k_8k`. Place the pretrained OGR weights at `data_root/model_data/rice_1B_stage2_8k_hf/`.

### 8.1 Build Arrow token cache

If `tokenizer.use_arrow_token_cache` is enabled, preprocess with:

```bash
python scripts/run_tokenize.py \
  --config configs/config_tuning.yaml \
  --split-mode train,eval,test
```

Or:

```bash
bash run_tokenize.sh
```

### 8.2 Training

Single GPU:

```bash
python scripts/run_train.py --config configs/config_tuning.yaml
```

Multi-GPU example:

```bash
torchrun --nproc_per_node=8 scripts/run_train.py \
  --config configs/config_tuning.yaml
```

Or:

```bash
bash run_train.sh
```

### 8.3 Inference

```bash
python scripts/run_inference.py \
  --config configs/config_tuning.yaml \
  --checkpoint /path/to/checkpoints/checkpoint-XXXX
```

Multi-GPU inference:

```bash
accelerate launch --num_processes=8 scripts/run_inference.py \
  --config configs/config_tuning.yaml \
  --checkpoint /path/to/checkpoints/checkpoint-XXXX
```

Inference writes 8 kb window logits. Window-level classification during training/eval uses `train.sigmoid_threshold` (default `0.5`). Regional ancestry assignment uses `integrate.thresholds`.

### 8.4 Integrate inference results

Convert logits to `[P_japonica, P_indica]` and merge JSONL coordinates into a BED-like table:

```bash
python scripts/run_integrate_results.py \
  --config configs/config_tuning.yaml \
  --tsv /path/to/metrics/inference_results_*.tsv \
  --jsonl data_root/jsonl_data/${DATASET_NAME}/test.jsonl \
  --output-dir /path/to/metrics
```

Or:

```bash
bash run_integrate_results.sh
```

### 8.5 Regional introgression analysis

Aggregate 8 kb windows into 256 kb / 64 kb Top-10 regions, assign Ind / Jap / uncertain groups, and plot genome-wide maps:

```bash
python scripts/run_analysis.py \
  --config configs/config_tuning.yaml \
  --input-tsv /path/to/metrics/inference_labels.bed.tsv \
  --output-dir /path/to/metrics/introgression_analysis \
  --fasta data_root/fasta_data/YF47/YF47_GWHBKAR00000000.genome.fasta \
  --annotation-gff data_root/annotation_data/chalk5.yf47.gff
```

Or:

```bash
bash run_analysis.sh
```

The same post-inference steps are also shown in `notebooks/run_post_inference_analysis.ipynb`.

## 9. Output layout

Results are saved under `{output_dir}/{model_name}/{dataset_name}/{run_name}/`:

```
{run_name}/
├── checkpoints/
├── logs/
└── metrics/
    ├── test_metrics.json
    ├── inference_results_*.tsv
    ├── inference_labels_*.tsv
    ├── inference_labels.bed.tsv
    └── introgression_analysis_*/
        ├── group_windows.tsv
        ├── group_{ind,jap,uncertain}_regions.bed
        ├── group_{ind,jap,uncertain,all}_genome_plot.png
        ├── chromosome_lengths.tsv
        └── introgression_proportions.tsv
```
