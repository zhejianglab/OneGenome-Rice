# Input provenance and scope

- `wx_alk_context.vcf.gz` + `.tbi` + `.coverage.json`: NEW public Wx demo input; 200 samples, 3,434 records, all 18 contributing context windows, ~113 KiB BGZF. Default config uses this set. GT/phase and alleles are preserved; non-GT fields are omitted. Hash-bound coverage prevents use outside the exported contexts. See [demo VCF details](../docs/WX_DEMO_VCF.md).
- `glutinous.vcf.gz`: historical four-candidate-region subset. It is **not** sufficient for a full-Chr6 scan.
- `glutinous.tsv`: the supplied 200-accession binary phenotype cohort. The caller must confirm label semantics; statistics record sorted label values and use mean(label1) minus mean(label0) for signed d.
- `osa1_r7.Chr3.gff3.gz`: supplied R7 Chr3 extract for the public NASQ config; no dependency on an external workspace GFF directory.
- `osa1_r7.Chr6.gff3.gz`: newly supplied Chr6-only features extracted from the workspace's `osa1_r7.all_models.gff3.gz`. Original source: MSU Rice Genome Annotation Project OSA1/R7 all-models GFF3. Coordinates were not shifted or lifted over. Chr6 gene/exon/CDS records are retained; explicit GFF/version/source header lines identify the release.
- `chr06.gff3.gz`, `chr03.gff3.gz`: historical OSA1r6 annotation, retained unchanged for legacy demos. They are not used for current Wx R7 summaries or tracks.
- `grain_length*`: unchanged legacy/NASQ demo inputs, not asserted to reproduce the final manuscript's chromosome-wide NASQ analysis.
- FASTA, full-Chr6 VCF and model weights are configured externally, not bundled. A full scan requires a separately configured complete VCF and CSI/TBI index; the default regional demo instead uses the supplied `wx_alk_context.vcf.gz` set. Reference preparation can create a new normalized-contig, indexed BGZF copy without modifying the original.

For R7, Wx (LOC_Os06g04200) spans Chr6:1,765,622–1,770,656 and ALK (LOC_Os06g12450) Chr6:6,748,358–6,753,338, both on the positive strand (1-based inclusive). A shared contig name does not establish that annotation/reference releases match.

For a fresh clone, see [input setup and downloads](../docs/INPUT_SETUP.md). The checker prints the exact missing path and official recovery command. Use public configurations (`wx_config.json` / `grain_length_config.json`), not someone else's ignored `*.local.json`. Model source: https://huggingface.co/ZhejiangLab/OneGenome-Rice .
