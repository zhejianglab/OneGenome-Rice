# Wx migration and validation notes

## Current default: regional open-source demo

The default is now Wx and ALK 40-kb regions: 18 full 32-kb context windows, two output cores and 80,000 output positions. Only `--full-chr6` (or an explicit full-mode config) enables the full 3,903-window / 489-core job. The ignored local config was updated to the same regional default without changing its input paths. Mode-specific manifest/result directories prevent accidental mixing.

Regional aggregation uses the same globally aligned, untruncated context windows as a full scan. Only the output cores are clipped. Sparse merged coordinates preserve the gap between the loci; gene summaries use reference-coordinate search rather than treating positions as contiguous offsets. Demo BH is over the union of finite tested regional positions, not full Chr6. Full mode retains whole-analysis BH. No full-chromosome landscape is generated from two regional outputs.

## Bundled Wx context VCF

`Data/wx_alk_context.vcf.gz` now makes the regional default independent of the full source VCF. Its 200 samples and 3,434 records cover all 18 context windows (two 96-kb unions). The exact VCF/index hashes and sample/coverage declaration are bundled in `.coverage.json`. All 686,800 sample-record GT/phase pairs and 3,600 sample-window reconstructed sequences/reference maps were checked against the full source and matched. Full mode and uncovered diagnostic windows reject the subset; existing machine-local full inputs are unchanged. See `WX_DEMO_VCF.md` and `wx_context_vcf_validation.json`.

## Scope

The current Wx implementation is in `Scripts/wx/`, based on the established `0902_muxi_fullChr` workflow. `docs/wx_source_provenance.json` records source-file hashes before adaptation. No source analysis outputs, GPU scheduling scripts, private fonts, large VCF or model weights were copied into the public application.

The four-region implementation is preserved as `Scripts/legacy_glutinous_pipeline.py`, with `1.legacy_glutinous.sh`. `Scripts/grain_length_pipeline.py`, its helper libraries, bundled legacy data and `1.grain_length.sh` remain unchanged. This migration is not a validation or silent correction of the separate NASQ branch.

## Changes

1. `1.glutinous.sh` now uses `wx_config.json` and the current fixed-horizon pipeline, in regional demo mode by default. `default_config.json` remains the legacy schema.
2. Config/input checks enforce whole-chromosome provenance for full mode, or verified context coverage for the bundled regional mode, plus numeric binary cohorts, indexed interval access and matching R7 annotation. Neither the old candidate subset nor the new context subset can masquerade as full-chromosome input.
3. `Data/osa1_r7.Chr6.gff3.gz` contains Chr6 features extracted from the existing OSA1/R7 all-models annotation. R6 data remain available only for legacy workflows. Wx and ALK R7 gene intervals are 1,765,622–1,770,656 and 6,748,358–6,753,338 (1-based inclusive), respectively.
4. Platform-specific hard-coded batch/count/length checks were replaced with bounded configuration validation. Public defaults preserve the scientific Wx settings; changed settings do not automatically reproduce paper numbers.
5. Per-sample coordinate counts, insertion-anchor means, full-causal softmax, inclusive token horizon, uniform expectation and directional edge masks are retained from the established workflow.
6. Inference supports explicit precision and Hugging Face attention backend. Model/tokenizer locality is configurable. Unsupported sliding attention, RoPE scaling or model architecture fails rather than silently producing a different attention definition.
7. Run/config/input/code fingerprints and tile metadata guard resumption. Worker failures terminate peer workers cleanly; incomplete tiles do not receive a final completion marker. A coordinator lock avoids two writers on the same run.
8. Tile-level group statistics are computed in bounded column blocks. Gene summaries cache each decompressed NPZ track per direction, not once per gene.
9. Paper-oriented figures use raw MWU P for F/RC, 5-kb display maxima and R7 regional gene-direction guides; global BH q remains available separately. Known-position barplots use the exact computed coordinates and arrays, not hard-coded P or d.
10. Optional representation diagnostics explicitly pair F and RC for each accession, eliminating the older batch-assembly error. Manifests record total diagnostic spans of 16/64 kb, obtained by extending 8/32 kb on either side of the midpoint.
11. Optional retention diagnostics save position-wise ratios and per-sample summaries, distinguish averaging rules, and explicitly report direction/cohort/full-horizon masks. The 91.6% statement is not hard-coded or claimed reproduced.

## Validation performed

- CPU unit and integration suite includes a tiny actual Mixtral eager-attention reference, streamed Q/K kernel, coordinate projection, real indexed toy FASTA/VCF reconstruction, strict input and R6 rejection, GPU visibility mapping, tile restart, global finite-position BH, gene summaries and PNG/PDF generation.
- Optional diagnostic tests exercise batch tails, reference-only invariance, 16/64-kb spans, centered covariance metrics and one-base/one-token assertions.
- An isolated temporary test environment was used so the user's scientific environment was not modified. Tests used Python 3.13, NumPy 1.26.4, PyTorch 2.8.0, Transformers 4.57.0, pysam 0.24.1 and cyvcf2 0.31.4.
- The ignored `wx_config.local.json` points to the complete VCF, FASTA, cohort and checkpoint already used in the workspace, with the new matched R7 annotation. Its indexed inputs, cohort, model artifacts and dependencies passed validation. It is a machine-local convenience file, not part of the public configuration or data distribution.
- CPU-only planning and shell/Python syntax checks were performed. Full test output is summarized in `docs/wx_validation.json`.

## Shared-GPU OOM fix and actual checkpoint smoke validation

The first regional run failed in the aggregation kernel with CUDA OOM while GPU 0 was largely occupied by an unrelated process. The aggregation previously formed a horizon-wide intermediate despite streaming the denominator. Both axes are now bounded by `block_rows`; aggregation uses in-place masked exponentiation to avoid large temporaries and masks future keys before exponentiation. Defaults are batch 1 / block rows 512. Decoder-only inference avoids unused vocabulary logits, and batch splitting occurs outside exception scope to release failed-call traceback tensors.

All 63 tests pass in the actual vllm environment. On a separate allowed A40, the actual OGR checkpoint passed a 256-token eager-reference comparison. One real sample with 32,041 tokens from a 32-kb reference window then completed the fixed-D16k forward calculation: peak allocated 3.09 GiB, peak reserved 3.88 GiB. See `wx_gpu_smoke.json`. This is a single-forward-window smoke test, not completion of the 200-accession demo or full Chr6. The original failed run directory and its diagnostic files are preserved; use a fresh run root after the code/config update.

## Not performed

No full 200-sample, 32-kb pretrained-model GPU scan, 64-kb embedding rerun, retention diagnostic, NASQ regression or permutation was run during this code migration. No revised manuscript P values, diagnostic values, retained-attention percentage or causal claims are implied by a test pass. Run the actual checkpoint kernel check and one tile on the intended accelerator before launching the full analysis.

Changing gene annotation alone does not require a model rerun, but gene summaries and annotation tracks must be regenerated. Existing workspace tile results lack the new run fingerprints; the new runner will not silently import/resume them. A future explicit legacy-results import would require separate validation and provenance, not renaming directories.

## Local quick start

From this application directory in a suitable inference environment:

```bash
CONFIG=wx_config.local.json bash 0.env_check.sh
CONFIG=wx_config.local.json bash 1.glutinous.sh --stage plan
python Scripts/wx/validate_attention_kernel.py --config wx_config.local.json \
  --device cuda:0 --output Results/local_kernel_check.json
CONFIG=wx_config.local.json bash 1.glutinous.sh --gpus 0 \
  --full-chr6 --tile-ids tile_0027 --run-root Results/glutinous/local_pilot
```

For the default demo, run without `--full-chr6`. When ready for full inference, retain `--full-chr6`, omit `--tile-ids`, select available GPUs and choose a fresh formal run root. All scientific outputs are generated under `Results/`, never over the source workspace results.
