# Attention-based prioritization of rice trait-associated loci

## Current workflows

The default **Wx / glutinousness** entry point analyzes two 40-kb regions around Wx and ALK. Use `--full-chr6` to opt in to the chromosome-wide analysis. Both modes use: 32,000-reference-bp windows, 8,000-bp stride, penultimate-layer attention, and an inclusive 16,000-nucleotide-token received-attention horizon. It replaces the historical four-region 8-kb method as the main Wx workflow; the open-source default remains a regional demo, not a whole-chromosome job.

The **grain-length / NASQ demo remains separate and unchanged**. It is retained for compatibility, not presented as the final validated NASQ analysis from the manuscript. See [archived demo documentation](docs/legacy_workflows.md). Final NASQ model, score, filtering and permutation versions must be supplied by that analysis's owner; changing the Wx implementation does not validate the NASQ statistics.

## First-run diagnostic and download guide

See [INPUT_SETUP.md](docs/INPUT_SETUP.md) for expected file locations, verified official model/FASTA/GFF sources and copyable recovery commands. Fresh clones should use `wx_config.json` or `grain_length_config.json`, not machine-specific `*.local.json` paths. The NASQ checker uses only grain-length inputs; bundled R7 Chr3 annotation replaces dependency on the author's GFF directory. The legacy statistical code is unchanged.

## 1. Install and configure

Use Python 3.10 or newer. Install a PyTorch build appropriate for your accelerator, then:

```bash
pip install -r requirements-wx.txt
```

Inference requires `torch`, `transformers`, `pysam`, `cyvcf2` and the scientific Python stack. The code does not require a MUXI-specific environment, hard-coded conda path, custom font or `torchrun`. The OGR checkpoint is a Mixtral causal model. Before a long run, compare the streaming kernel to the checkpoint's eager attention on your installed runtime.

Edit `wx_config.json`, or copy it to `wx_config.local.json`. All relative paths resolve against the configuration file's directory. A `CONFIG` environment variable selects an alternative config for shell entry points:

```bash
CONFIG=wx_config.local.json bash 0.env_check.sh
CONFIG=wx_config.local.json bash 1.glutinous.sh --stage plan
```

The local config is ignored by Git. The public regional config uses the bundled `wx_alk_context.vcf.gz` and coverage manifest. Reference FASTA and model weights must still be prepared; a complete chromosome VCF is only required for full mode.

### Required inputs

| Config field | Input |
|---|---|
| `data.vcf` | Bundled Wx/ALK context-window BGZF VCF by default; complete Chr6 VCF for full mode |
| `data.vcf_index` | CSI/TBI path, or `null` to discover the standard adjacent index |
| `data.vcf_scope` | `context-windows` for the bundled demo, `whole-chromosome` for a complete source |
| `data.vcf_coverage` | Hash-bound coverage manifest required for a context-window VCF |
| `data.vcf_scope_confirmed` | For whole-chromosome inputs, set true only after confirming completeness |
| `data.fasta` | Indexed OSA1/R7 FASTA, contig `6`; BGZF FASTA needs `.fai` and `.gzi` |
| `data.annotation_gff` | Matching OSA1/R7 Chr6 annotation; supplied as `Data/osa1_r7.Chr6.gff3.gz` |
| `data.model` | Local Hugging Face OGR model/tokenizer directory, monolithic or sharded weights |
| `samples.phenotype` | TSV with `SampleID` and numeric binary `Trait` labels; default 200 samples |

**The public default includes a new small VCF:** `Data/wx_alk_context.vcf.gz` (115,397 bytes; 200 samples; 3,434 records), plus `.tbi` and `.coverage.json`. It was exported from the established full source without variant/allele filtering and preserves exact GT/phase; unused INFO/non-GT FORMAT fields are omitted. All 18 default context windows are covered. The manifest binds VCF/index hashes, reference convention, coverage and cohort. Changed regions/windows/cohorts are rejected if coverage is insufficient. The old `Data/glutinous.vcf.gz` remains a different historical subset and is not substituted.

Full mode requires a separate complete Chr6 VCF; a header declaring full chromosome length is not proof of variant coverage. Copy the public config, set `data.vcf`, `data.vcf_index`, `data.vcf_scope="whole-chromosome"`, `data.vcf_scope_confirmed=true`, and remove/set `data.vcf_coverage=null` after obtaining and verifying the full input. Use that config with `--full-chr6`. A plan can be generated before supplying inputs, but inference rejects the bundled subset for full mode.

The default analysis end is 31,247,557, matching the established workspace analysis. It is an analysis extent, not the complete R7 FASTA length. Terminal FASTA bases beyond this end are not analyzed. Coordinate, sample-count, batch-size and block-size settings are configurable; changing them creates a new scientific run and may change the results.

The old `chr06.gff3.gz` and `chr03.gff3.gz` are retained for legacy demos. The Wx entry point rejects R6 annotation rather than silently aligning it to R7 coordinates.

### Prepare a reference without overwriting existing files

If the source FASTA uses `Chr6` rather than `6`, create a new BGZF/indexed copy:

```bash
bash 0.env_check.sh --reference-source /path/to/original_osa1_r7.fa.gz
# Or download and prepare the configured missing reference:
bash 0.env_check.sh --download-reference
```

These explicit operations normalize `Chr`/`chr` prefixes, preserve the source and refuse to overwrite an existing target or indexes. They do not download the VCF or checkpoint. The command then performs the other input checks, which may still report missing files.

## 2. Demo by default; full chromosome only on request

| Mode | Output positions | 32-kb context windows | Output cores | BH family |
|---|---:|---:|---:|---|
| Default Wx/ALK demo | 80,000 | 18 | 2 | Finite positions across both demo regions, separately for F/RC/sum |
| `--full-chr6` | 31,247,557 | 3,903 | 489 | Finite positions across full analysis interval, separately for F/RC/sum |

Default output intervals are BED `[1748138,1788138)` for Wx and `[6730847,6770847)` for ALK, each 40 kb around the R7 gene midpoint. These are **output** intervals: all globally aligned 32-kb input windows intersecting them are retained, including flanking context outside the output intervals. Input windows are not truncated at demo boundaries, and D=16,000 tokens remains unchanged. Thus the positional raw scores/statistics use the same contributing windows as the full scan; BH q values differ because the test family is smaller.

The configuration `analysis.mode` defaults to `regions`, with editable nonoverlapping `analysis.regions` BED intervals. `--full-chr6` writes a separate effective full-scan config; it does not mutate your demo config. Default results go to `Results/glutinous/current/regions/` or `Results/glutinous/current/full_chr6/`, and manifests are separated by mode as well. An explicit `--run-root` overrides the output path; do not reuse one root for different modes.

## 3. Plan, validate, pilot and run

Run from this application directory (the scripts also work from other working directories).

```bash
# CPU-only planning: no model, VCF or GPU is required.
bash 1.glutinous.sh --stage plan

# Full indexed-input and dependency checks, without loading model weights.
bash 0.env_check.sh

# Short numerical check against the actual checkpoint; choose a device.
python Scripts/wx/validate_attention_kernel.py \
  --config wx_config.json --device cuda:0 --output Results/kernel_check.json

# Run the default two-region demo. Restart to resume compatible tiles.
bash 1.glutinous.sh --gpus 0

# Opt-in full-Chr6 planning and a one-tile pilot:
bash 1.glutinous.sh --full-chr6 --stage plan
bash 1.glutinous.sh --full-chr6 --gpus 0 --tile-ids tile_0027 \
  --run-root Results/glutinous/full_pilot

# Opt-in full scan:
bash 1.glutinous.sh --full-chr6 --gpus 0,1
```

In full-Chr6 mode, the 64-kb tiling produces 489 disjoint cores and 3,903 scientific windows. In demo mode only two clipped output cores and their 18 required context windows are processed. Tile size controls engineering work units; it does not change the 32-kb scientific window. Adjacent cores may recompute overlapping input windows, but each core is written once and per-position aggregation is sample-specific.

`--gpus` refers to logical indices **inside inherited `CUDA_VISIBLE_DEVICES`**. For example, with `CUDA_VISIBLE_DEVICES=3,7`, `--gpus 0,1` starts workers on those two allowed devices, not physical devices 0 and 1. Without `--gpus`, all visible devices are used. `--workers N` can reduce the selected GPU count. Each worker loads one persistent model; there is no distributed gradient training.

To prioritize output near Wx, set `tiling.order` to `wx_outward` and use a new run root. This changes scheduling, not the attention definition.

## 4. Outputs and postprocessing

```text
Results/glutinous/current/{regions,full_chr6}/
├── run_manifest.json             # config, input identities and code hashes
├── pipeline_plan.json
├── worker_gpu_*.log
├── tiles/tile_*/
│   ├── fwd.npy / rev.npy          # [samples, core bases], float32; missing coverage NaN
│   ├── positions.npy             # 1-based reference positions
│   ├── coverage.npz              # coverage/count summaries
│   ├── stats.npz                 # raw MWU P, group means and signed Cohen's d
│   ├── metadata.json
│   └── .done                     # written only after atomic completion
├── chr6_stats.npz                # selected reference positions, raw P, effect and scope-specific BH q
├── chr6_stats.summary.json       # analysis mode, exact output intervals and BH scope
├── chr6_gene_summary.tsv         # descriptive gene-body summaries, not gene-level P
└── figures/
    ├── chr6_raw_mwu_landscape.*   # FULL MODE ONLY; 5-kb display maxima
    ├── Wx_40kb_raw_mwu.*
    ├── ALK_40kb_raw_mwu.*
    └── known_variants.*          # tables/bars for the two known Wx positions
```

Figures are generated from the computed arrays, never hard-coded manuscript P values or ranks. Their layout is a reproducible analysis output, not a byte-for-byte reconstruction of the final assembled manuscript plate. Regional shading and direction tracks use the matched R7 GFF; they are gene-body guides, not full exon/intron transcript models. Display bins take the maximum positional −log10(raw P); they are not separate window tests.

Postprocess a complete run without rerunning attention:

```bash
# Default demo postprocessing:
bash 1.glutinous.sh --stage merge
bash 1.glutinous.sh --stage plot
# Full mode postprocessing must retain the explicit mode flag:
bash 1.glutinous.sh --full-chr6 --stage merge
bash 1.glutinous.sh --full-chr6 --stage plot
```

Merge refuses incomplete tiles for the selected mode. Full mode applies BH across the full Chr6 analysis interval; demo mode applies BH jointly across the union of the two demo output regions. Each is independent for F, RC and within-sample directional sum. No per-tile FDR is substituted. The NPZ, summary JSON, gene table and plot manifest identify the mode/BH scope. Regional arrays preserve sparse reference coordinates: the gap between Wx and ALK is not analyzed, filled or plotted as a full-chromosome landscape. Gene ranks in demo outputs are descriptive ranks only among overlapping genes, not chromosome-wide ranks.

## 5. Optional diagnostics

### Correctly paired representation diagnostics

The optional two control intervals lie outside the small demo VCF coverage. Use a full source config (or export a wider verified subset) for this diagnostic. It fails before model loading if the requested windows are not covered, rather than silently treating omitted variants as reference.

```bash
bash 1.glutinous.sh --stage diagnostics --device cuda:0 \
  --run-root Results/glutinous/diagnostic_run
```

For every accession, forward and RC token-mean embeddings are computed separately and averaged by accession identity. Whole-forward and whole-RC batches are **not** interpreted as alternating pairs. Decoder layers are recorded by explicit negative and resolved zero-based indices; for the 12-layer OGR checkpoint the defaults resolve to 6, 9, 10 and 11.

Wx/ALK windows extend 8 or 32 kb **on either side** of the gene midpoint, giving total reference spans of 16 or 64 kb. Two controls span 40 kb each. Their window manifest records both the one-sided extent and total span; these diagnostic sizes are different from the 32-kb total input window of the association scan.

Outputs include per-window embeddings/sample IDs, centered top-PC variance fractions and covariance participation ratios `(Σλ)²/Σλ²`, a metrics table and plot. Invariant inputs have undefined variance ratios, recorded as NaN, rather than a fabricated collapse score. Existing historical layer-selection numbers are not copied or guaranteed to remain unchanged. This optional 64-kb inference can require substantially more memory than the main scan.

### Fixed-horizon attention retention

```bash
bash 1.glutinous.sh --stage retention --start 1752000 --device cuda:0 \
  --run-root Results/glutinous/retention_run
# Shorter cohort diagnostic; explicitly records the first N phenotype rows:
bash 1.glutinous.sh --stage retention --sample-limit 4 --device cuda:0 \
  --run-root Results/glutinous/retention_smoke
```

Within one configured 32-kb input window, this calculates raw fixed-horizon / unrestricted received attention per token **before** uniform normalization or reference projection. By default only positions with a complete horizon are included. F/RC are reported separately; per-sample TSV and position-ratio NPZ are retained. The JSON distinguishes the mean of per-sample position-wise means from a pooled-token mean; the TSV also reports ratios of attention sums, which are not the same statistic.

The code does not assume or hard-code 91.6%. This is a fresh, explicitly defined diagnostic; a manuscript retention claim must match the recorded cohort, directions, boundary mask and averaging rule. Direct CLI `retention_diagnostic.py --include-incomplete` provides a sensitivity analysis, not the default scan mask.

## 6. Scientific definitions

- Full causal softmax is calculated over every causal key. Only the **received-attention aggregation** is restricted to query rows `q=p..p+D`, including self. Softmax is not renormalized inside the band.
- The raw column sum is divided by the uniform-causal expectation `E[p]=Σ(q=p..p+D) 1/(q+1)` using zero-based token indices. With D=16,000 there are 16,001 query positions.
- Positions without a full token horizon are masked. Forward and RC have opposite directional edge masks; no zero padding or shortened-D inference is used.
- Inserted tokens map to the reference anchor; duplicate coordinates are averaged within sample/window, then windows are averaged with independent per-sample counts. Both directions refer to the same accessions, not twice the sample size.
- Context-subset inputs are checked against their coverage manifest before window reconstruction; optional windows outside coverage are rejected. The pseudo-consensus follows the original explicit policy: ref/alt heterozygotes choose alt; alt/alt choose the larger VCF index; missing alleles become N; sequence-resolved deletion keeps the anchor and masks the remaining REF span. This is not phased diploid haplotype assembly. Variant anchors inside each window are reconstructed locally, as in the source workflow.
- Two-sided MWU tests compare the two phenotype groups. Cohen's d is `(mean(label1)-mean(label0))/pooled_SD` for sorted numeric label values; consult stored `group_values`. No PC or kinship covariate is included in this binary-trait branch. The output is trait-associated positional/regional prioritization, not a causal effect estimate.
- Gene-body metrics are descriptive and sensitive to gene length and the number of tested bases. Minimum positional q is not a calibrated gene-level P value.

## 7. Resume safety and resources

Run manifests compare the scientific configuration, indexed inputs, phenotype and annotation content hashes, model artifact identities and workflow code hashes. Large VCF/FASTA/weight files use resolved path, size and modification time rather than expensive full-file hashes. Completed tiles must carry the same run fingerprint. Changed inputs/config/code require a **new run root**; undocumented legacy tiles are not automatically imported. One coordinator lock prevents competing coordinators from writing the same run. Failed/preempted temporary tiles are recomputed, while compatible completed tiles remain intact.

Do not edit a configuration or shared manifest paths while a run is active. Use separate config/manifest/output paths for concurrent analyses with different settings.

The default demo stores only 80,000 output positions (about 128 MB for the two float32 cohort matrices, plus statistics and scratch). A demo still evaluates full 32-kb contexts for 200 samples and can be GPU-intensive. In **full mode**, the 200-sample chromosome matrices alone occupy about 50 GB; statistics, scratch and temporary outputs need additional space. Plan approximately 80–120 GB or more. Global BH sorting and whole-chromosome plotting require substantial host RAM. Start with a kernel check and one tile, and estimate runtime on your own accelerator. A CPU plan or test pass is not a full GPU-run validation.

### CUDA out-of-memory on a shared GPU

The default `runtime.batch_size` is now 1 and `runtime.block_rows` 512. Both the full-causal denominator and fixed-horizon aggregation stream over key blocks: no `[heads, row_block, D + row_block]` probability tensor is retained. This changes memory use, not window size, horizon or the softmax domain. The extractor calls the decoder backbone directly, avoiding unused long-context language-model logits. Batch retries release failed-call traceback references before splitting.

If a GPU is already heavily occupied, select another **allowed** logical GPU or wait for available memory. Do not terminate other users' processes. A real single-sample / 32-kb forward smoke test on an A40 used about 3.1 GiB peak allocated memory (3.9 GiB peak reserved); this is not a guarantee for every haplotype, precision or concurrent GPU load.

After changing code/configuration, use a new run root, for example:

```bash
CONFIG=wx_config.local.json bash 1.glutinous.sh --gpus 1 \
  --run-root Results/glutinous/regions_lowmem
```

GPU IDs remain logical indices within `CUDA_VISIBLE_DEVICES`; check scheduler visibility before choosing `1`. An old failed directory is preserved, including logs and incomplete temporary tiles, and is not silently resumed after the run fingerprint changes. Worker failures now also show the end of the underlying log in the terminal.

## 8. Tests

```bash
USE_TF=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m unittest discover -s Scripts/wx/tests -v
python -m compileall -q Scripts/wx
```

Tests cover streamed/full attention equality, a checkpoint-free tiny Mixtral eager comparison, indel coordinate mapping, sample-specific counts, forward/RC pairing, correct diagnostic spans, finite-position BH, input/annotation checks, resume mismatches, real indexed toy FASTA/VCF reconstruction, tile/statistic merging and figure generation. They do not run the 1B pretrained model or claim reproduction of the original manuscript numbers.

See [migration and validation notes](docs/WX_MIGRATION.md) for what changed, and [source provenance](docs/wx_source_provenance.json) for the established workflow baseline.

## Legacy entry points

```bash
# Historical four-candidate-region glutinous demo, isolated output lineage:
bash 1.legacy_glutinous.sh
# Historical grain-length/NASQ demo; not changed by the Wx migration:
bash 1.grain_length.sh --gpus 0,1
# Legacy environment checker:
CONFIG=default_config.json bash 0.env_check.sh
```

The historical combined config remains `default_config.json`; current Wx uses `wx_config.json`; the public NASQ demo now defaults to `grain_length_config.json` with matching R7 Chr3 annotation and actionable input checks. The NASQ analysis code itself is unchanged. Preserve the different schemas and result lineages when reusing historical CSV outputs.
