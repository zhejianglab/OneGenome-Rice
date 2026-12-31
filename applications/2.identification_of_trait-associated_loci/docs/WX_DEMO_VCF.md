# Bundled Wx / ALK context VCF

## Files and size

```text
Data/wx_alk_context.vcf.gz                115,397 bytes (~113 KiB), BGZF
Data/wx_alk_context.vcf.gz.tbi            tabix index
Data/wx_alk_context.vcf.gz.coverage.json  coverage/cohort/export declaration and hashes
```

The default public `wx_config.json` uses these files. The original `glutinous.vcf.gz` is preserved for the old demonstration; no source VCF or prior scientific output was overwritten. The machine-local `wx_config.local.json` continues to use its existing complete source.

- Cohort: the same 200 accessions as `Data/glutinous.tsv`.
- Records: 3,434 variant sites, including sites without an ALT carrier in the selected cohort (no post-subset filtering).
- VCF SHA256: `0437a34c95ee70bcfd13478413aa99c0b7b3adddc01bcd6d74df46c99e2f983b`.
- Genotype handling: preserve every selected sample's GT/phase and the full ALT list. No allele renumbering, missing-GT replacement, quality filtering or AF filtering during export.
- Format reduction: retain GT; omit other FORMAT/INFO population aggregates because pseudo-consensus reconstruction does not use them. Reference spans/END are retained as required for spanning/symbolic records. This is not a general-purpose cohort-frequency VCF.

## Why the export extends beyond the plotted regions

| Locus | Output BED interval | Context coverage BED interval |
|---|---|---|
| Wx | `[1748138,1788138)` | `[1720000,1816000)` |
| ALK | `[6730847,6770847)` | `[6704000,6800000)` |

Each output interval is 40 kb, but nine overlapping 32-kb windows contribute to it. Their union spans 96 kb per locus. Exporting only the 40-kb displayed interval would omit variants in actual model context. The new VCF therefore covers both complete 96-kb context unions (192 kb total).

Variant selection follows the existing window-local policy: the VCF anchor `POS-1` must lie within a covered BED interval. The consensus builder ignores variants anchored before a window even if their REF/END overlaps it; this policy was not changed by the export. Both invariant and variant-containing windows are valid inputs.

## Coverage enforcement

The public config declares `data.vcf_scope="context-windows"` and supplies `data.vcf_coverage`. The checker verifies:

1. The manifest identifies R7, numeric contig 6 and BED coordinates.
2. Every required 32-kb input window is completely contained in declared coverage.
3. The requested cohort is supported.
4. Actual VCF/index SHA256 matches the declaration; the normal indexed/sample checks also run.

The run fingerprint includes the coverage manifest. Changing regions, window sizes, cohorts or data may require a new export and always requires a compatible new run lineage. Do not edit coverage ranges or checksums to make an incompatible file appear complete.

`--full-chr6` planning is allowed without inputs, but full inference rejects the subset even though its VCF header correctly retains the full reference chromosome length. To scan full Chr6, provide a complete source VCF, set `vcf_scope="whole-chromosome"`, confirm its completeness and remove/null the subset coverage path.

The optional representation diagnostic includes control intervals at 3.00–3.04 Mb and 4.50–4.54 Mb, outside this subset. It requires the complete source or a wider verified export and fails before model loading if coverage is insufficient. The standard retention diagnostic window is covered; arbitrary new windows are checked.

## Reproduce or create a wider regional subset

Requires a complete indexed source VCF; do not use the old candidate subset as the source.

```bash
python Scripts/wx/export_demo_vcf.py \
  --config wx_config.json \
  --source /path/to/complete_chr6.vcf.gz \
  --source-index /path/to/complete_chr6.vcf.gz.csi \
  --output /path/to/new_context.vcf.gz \
  --confirm-complete-source
```

The command generates the VCF, `.tbi` and `.coverage.json`, refuses to overwrite existing outputs, and extracts the union of all required context windows from the supplied regional config. Source completeness is an explicit provenance declaration; a VCF header cannot establish it automatically. Point a copied config to all three new paths together.

## Validation against the established full source

See `wx_context_vcf_validation.json`:

- All 3,434 variant alleles/coordinates and **686,800 sample-record GT/phase pairs** matched the source.
- All **3,600 sample-window pseudo-consensus sequences** (18 windows × 200 samples) matched the source, including forward/RC coordinate maps.
- Public subset inputs passed the normal checks with the existing local reference/model.
- Full-mode misuse, missing context, changed hashes and out-of-coverage diagnostic windows are tested and rejected.
- No new GPU inference was performed to produce this subset. Sequence/coordinate equality does not establish model-checkpoint identity; normal checkpoint validation still applies to a downloaded model.

Fresh users now need to prepare only the external model/reference dependencies for the regional demo, not the full Chr6 VCF. Full-chromosome data remain a separate prerequisite only for the optional full scan.
