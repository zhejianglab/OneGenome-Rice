# Place the complete OGR model/tokenizer here

From the application directory:

```bash
python -m pip install 'huggingface_hub>=0.34'
hf download ZhejiangLab/OneGenome-Rice \
  --revision 6d358801465c3664771a072ec1773e408e2c006b \
  --local-dir Data/OneGenomeRice_model
```

Official model: https://huggingface.co/ZhejiangLab/OneGenome-Rice

Place `config.json`, `tokenizer_config.json`, `tokenizer.json`, optional special-token/generation metadata and `model.safetensors` directly in this directory, not an extra nested subdirectory. For sharded snapshots include the weight index and every referenced shard. This README alone is not a checkpoint.

Alternatively set `data.model` (Wx) or `paths.model` (NASQ) to an existing complete model directory. Do not distribute another user's absolute `.local.json` paths.

Run `bash 0.env_check.sh` (Wx) or `CONFIG=grain_length_config.json bash 0.env_check.sh` (NASQ). Missing inputs produce explicit target paths and recovery commands. See [input setup](../../docs/INPUT_SETUP.md). The public snapshot revision is documented, but its weights have not been checksum-compared with the historical private analysis checkpoint; run the appropriate numerical kernel check before scientific inference.
