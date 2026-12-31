# Attention-based prioritization of rice trait-associated loci

The default open-source demo analyzes **40-kb regions around Wx and ALK**, using the current fixed-horizon attention method. A full Chr6 scan requires the explicit `--full-chr6` flag. Grain-length/NASQ remains a separate legacy demo.

**[First-run downloads and input fixes](docs/INPUT_SETUP.md)** · **[Complete setup, methods and usage](Readme_en.md)** · **[Migration and validation](docs/WX_MIGRATION.md)**

```bash
# Default demo: 18 context windows, two output regions, no inference during plan.
bash 1.glutinous.sh --stage plan
# After configuring inputs: run the two regions.
bash 0.env_check.sh
bash 1.glutinous.sh --gpus 0

# Opt in to the full 3,903-window chromosome scan (supply a full VCF first):
bash 1.glutinous.sh --full-chr6 --stage plan
bash 1.glutinous.sh --full-chr6 --gpus 0,1
```

For this workspace, use `CONFIG=wx_config.local.json` with the shell commands. That ignored local config points to the established indexed inputs. Regional inference still uses complete 32-kb context windows extending outside the output regions, with the same 16,000-token horizon. Regional BH is over the union of the two regions, not full Chr6. Demo and full outputs/manifests are separated automatically.

The default demo now includes `Data/wx_alk_context.vcf.gz` (about 113 KiB, 200 samples, 3,434 records), its TBI index and a hash-bound coverage manifest. It covers all 18 required 32-kb contexts, not just the 40-kb output intervals. No complete Chr6 VCF is needed for the default demo. `--full-chr6` still requires a separate complete source VCF and whole-chromosome config; the small subset is explicitly rejected for that mode. The historical `glutinous.vcf.gz` is retained only for the old demo. Run the checkpoint kernel check before inference; see the full guide.

## Fresh clone: NASQ / GS3 setup

```bash
CONFIG=grain_length_config.json bash 0.env_check.sh
# Follow each [MISS] item's exact target path and official download command.
# To prepare the missing reference explicitly:
CONFIG=grain_length_config.json bash 0.env_check.sh --download-reference
```

The public NASQ config uses `Data/OneGenomeRice_model` and the supplied R7 Chr3 GFF. Do not distribute the machine-specific `grain_length_config.local.json`. Model download: [ZhejiangLab/OneGenome-Rice](https://huggingface.co/ZhejiangLab/OneGenome-Rice); see the [setup guide](docs/INPUT_SETUP.md) for the pinned revision and expected file layout. A regular check is read-only and returns nonzero when required inputs are missing.
