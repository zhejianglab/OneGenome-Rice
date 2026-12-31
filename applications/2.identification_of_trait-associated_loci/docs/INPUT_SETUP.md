# First-run input checks and downloads

Run the commands **from this application directory**. Activate the Python environment intended for inference first.

## 1. Choose a public configuration, not another user's local paths

```bash
# Wx regional demo
bash 0.env_check.sh
# NASQ / GS3 regional demo
CONFIG=grain_length_config.json bash 0.env_check.sh
```

`wx_config.json` and `grain_length_config.json` are portable public configurations. Their inputs live under `Data/` by default. `*.local.json` files are ignored machine-specific overrides: do not redistribute a file pointing to `/mnt/.../Workspace/<someone>/...` and expect a fresh clone to contain those files.

The NASQ checker now checks only grain-length inputs and shared reference/model dependencies. It does not require unrelated glutinous VCF, phenotype or R6 annotation files. The legacy combined checker remains available with `CONFIG=default_config.json`.

For each missing item the checker prints:

```text
[MISS] Model/tokenizer incomplete: ...
  Expected: /your/clone/.../Data/OneGenomeRice_model
  Source: https://huggingface.co/ZhejiangLab/OneGenome-Rice
  ... exact download command ...
```

A missing or invalid prerequisite returns exit code 1. A regular check loads no model weights, makes no network request, and does not download/repair/overwrite files. Preparation is opt-in using the flags below. Successful files/index/dependency checks are not a GPU-memory test, checkpoint-equivalence proof or NASQ statistical validation.

## 2. Model and tokenizer

Official model: <https://huggingface.co/ZhejiangLab/OneGenome-Rice>. The older repository spelling in the root README redirects to this canonical ID. Public metadata identified an ungated Mixtral snapshot with `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` and `model.safetensors`.

```bash
python -m pip install 'huggingface_hub>=0.34'
hf download ZhejiangLab/OneGenome-Rice \
  --revision 6d358801465c3664771a072ec1773e408e2c006b \
  --local-dir Data/OneGenomeRice_model
```

The revision is pinned in the public configuration's `resources` section; record changes if using another revision. The downloaded model was NOT checksum-compared with the historical private analysis checkpoint. After downloading, run the attention kernel validation on your runtime before using the model for scientific inference.

Expected layout:

```text
Data/OneGenomeRice_model/
├── config.json
├── tokenizer_config.json
├── tokenizer.json
├── special_tokens_map.json
└── model.safetensors
```

A complete sharded snapshot is also supported; its index and every referenced shard must exist. Do not place everything inside an extra `Data/OneGenomeRice_model/OneGenome-Rice/` directory. If a complete model already exists elsewhere, change `data.model` (Wx) or `paths.model` (NASQ) instead of copying large weights. The checker prints the exact resolved target and missing files. A placeholder README or an empty directory is not a model.

## 3. R7 reference FASTA

Official R7 resource page: <https://rice.uga.edu/download_osa1r7.shtml>.

Source FASTA: <https://rice.uga.edu/osa1r7_download/osa1_r7.asm.fa.gz>.

```bash
# NASQ: download, normalize contig names, prepare BGZF and indexes
CONFIG=grain_length_config.json bash 0.env_check.sh --download-reference
# Wx: same shared default Data/ location
bash 0.env_check.sh --download-reference
```

The explicit operation creates:

```text
Data/osa1_r7.asm.fa.gz
Data/osa1_r7.asm.fa.gz.fai
Data/osa1_r7.asm.fa.gz.gzi
```

Both workflows expect numeric chromosome names (`3`, `6`), not `Chr3`/`Chr6`. The preparation helper normalizes `Chr`/`chr` prefixes and produces BGZF random-access files. Merely renaming a downloaded ordinary-gzip file does not create BGZF or indexes.

If you have a local R7 FASTA:

```bash
CONFIG=grain_length_config.json bash 0.env_check.sh \
  --reference-source /path/to/original_R7.fa.gz
```

This prepares a **new** configured target and never replaces the source or an existing target. If only indexes are missing for an already suitable plain/BGZF reference:

```bash
CONFIG=grain_length_config.json bash 0.env_check.sh --repair-reference-index
```

That flag explicitly authorizes index creation/rebuilding. An ordinary-gzip error requires preparation into a new target, not silently converting an existing reference. Other missing prerequisites are still reported after reference preparation; exit code 1 does not necessarily mean that the reference preparation failed.

## 4. R7 gene annotation

Matching chromosome GFF files are supplied in the repository:

- NASQ: `Data/osa1_r7.Chr3.gff3.gz`.
- Wx: `Data/osa1_r7.Chr6.gff3.gz`.

You do not need the original author's GFF directory. Both are chromosome extracts of the official OSA1/R7 all-models annotation. Do not substitute the legacy R6 `chr03.gff3.gz` / `chr06.gff3.gz` files.

If the bundled R7 file is missing, restore it from the repository or run:

```bash
CONFIG=grain_length_config.json bash 0.env_check.sh --download-annotation
# Wx counterpart
bash 0.env_check.sh --download-annotation
```

The helper downloads <https://rice.uga.edu/osa1r7_download/osa1_r7.all_models.gff3.gz>, selects the configured chromosome and writes the configured target. Existing annotation targets are not overwritten. To use a full matching R7 GFF already on disk, set `paths.grain_length_gene_annotation` (NASQ) or `data.annotation_gff` (Wx).

## 5. VCF, phenotype and region inputs

### NASQ demo

The repository supplies:

```text
Data/grain_length.vcf.gz
Data/grain_length.vcf.gz.tbi
Data/grain_length.tsv
Data/grain_length_regions.bed
```

Restore missing files from this application in the repository, or point the `grain_length_*` config fields to compatible replacements. A model/reference download does not supply phenotype or sample variants. Check sample IDs, numeric chromosome names and coordinate conventions. The default source phenotype contains 2,100 rows, of which 2,099 match the bundled VCF; the checker reports the match count. The demo runner uses 50 randomly selected matched samples unless explicitly changed. This is not a frozen 200-sample paper cohort.

### Wx current fixed-horizon demo / full scan

The default regional demo now supplies a new small input set:

```text
Data/wx_alk_context.vcf.gz                  # 115,397 bytes, ~113 KiB
Data/wx_alk_context.vcf.gz.tbi
Data/wx_alk_context.vcf.gz.coverage.json
Data/glutinous.tsv                         # the matching 200-accession cohort
```

The VCF contains 3,434 records and 200 samples. Its anchor coverage is BED `[1720000,1816000)` and `[6704000,6800000)`, i.e. the full union of the 18 contributing 32-kb windows, not just the two displayed 40-kb output intervals. All ALT alleles and sample GT/phase are unchanged; INFO and non-GT FORMAT aggregates are omitted because the attention reconstruction does not use them. The manifest records SHA256 for the VCF and index, coverage, sample IDs and export provenance. Restore all three VCF/index/manifest files together if one is missing or mismatched.

**New users no longer need the full Chr6 VCF for the default Wx demo.** Set up the public reference/model and run the public config. The historical `glutinous.vcf.gz` remains an older different subset; do not rename it as the new context VCF.

A complete Chr6 VCF is still needed for `--full-chr6`. No full-input download URL is configured. Once a verified complete input is available, copy `wx_config.json` to your own config and change:

```json
"vcf": "/path/to/complete_chr6.vcf.gz",
"vcf_index": "/path/to/complete_chr6.vcf.gz.csi",
"vcf_scope": "whole-chromosome",
"vcf_scope_confirmed": true,
"vcf_coverage": null
```

Use that config with `--full-chr6`. Setting a flag or a full contig length in a subset header does not turn regional data into chromosome-wide variants; inference explicitly rejects that combination.

The optional layer diagnostics include two control intervals outside the default subset. They require the full source or a wider verified subset. The default retention window is covered; arbitrary new retention windows are checked too.

For export/reproduction details, see [WX_DEMO_VCF.md](WX_DEMO_VCF.md).

## 6. Dependencies and rerun

Install PyTorch for your accelerator using <https://pytorch.org/get-started/locally/>. Scientific dependencies:

```bash
python -m pip install -r requirements-wx.txt
# Additional packages for the legacy NASQ demo:
python -m pip install -r requirements-nasq.txt
```

The checker maps import names to actual pip package names, e.g. `Bio` → `biopython`, `sklearn` → `scikit-learn`, and prints installation commands for the active Python interpreter. `--skip-model` and `--no-runtime-dependency-check` are explicitly labeled partial checks, not inference readiness.

After completing setup:

```bash
CONFIG=grain_length_config.json bash 0.env_check.sh
CONFIG=grain_length_config.json bash 1.grain_length.sh \
  --smoke-test --smoke-samples 50 --gpus 0 --workers 1
```

NASQ scientific code was not changed by the input-check improvements. Known regression, combined-score and attention-extractor caveats still require separate analysis-owner validation; they cannot be certified by file existence checks.
