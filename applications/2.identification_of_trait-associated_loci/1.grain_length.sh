#!/usr/bin/env bash
set -euo pipefail
export USE_TF="${USE_TF:-0}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-${ROOT_DIR}/grain_length_config.json}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT_DIR}/Results/.mplconfig}"
mkdir -p "${MPLCONFIGDIR}"

CONDA_SH="$(python - "${CONFIG}" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    cfg = json.load(fh)
print(cfg["environment"].get("conda_sh", ""))
PY
)"
CONDA_ENV="${CONDA_ENV:-$(python - "${CONFIG}" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    cfg = json.load(fh)
print(cfg["environment"].get("conda_env", ""))
PY
)}"

if [[ -n "${CONDA_ENV}" ]]; then
    if [[ -n "${CONDA_SH}" && -f "${CONDA_SH}" ]]; then
        source "${CONDA_SH}"
    fi
    conda run --no-capture-output -n "${CONDA_ENV}" \
        python "${ROOT_DIR}/Scripts/grain_length_pipeline.py" --config "${CONFIG}" "$@"
else
    python "${ROOT_DIR}/Scripts/grain_length_pipeline.py" --config "${CONFIG}" "$@"
fi
