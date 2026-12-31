#!/usr/bin/env bash
set -euo pipefail
export USE_TF="${USE_TF:-0}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-${ROOT_DIR}/wx_config.json}"
if [[ ! -f "${CONFIG}" ]]; then
    printf '[MISS] Configuration file not found: %s\n' "${CONFIG}" >&2
    printf "Use wx_config.json for Wx, or CONFIG=grain_length_config.json bash 0.env_check.sh for NASQ.\nDo not copy another machine's *.local.json paths.\n" >&2
    exit 1
fi

CONDA_SH="$(python - "${CONFIG}" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    cfg = json.load(fh)
print(cfg.get("environment", {}).get("conda_sh", ""))
PY
)"
CONDA_ENV="${CONDA_ENV:-$(python - "${CONFIG}" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    cfg = json.load(fh)
print(cfg.get("environment", {}).get("conda_env", ""))
PY
)}"

CHECK_SCRIPT="$(python - "${CONFIG}" "${ROOT_DIR}" <<'PYCFG'
import json,sys
from pathlib import Path
cfg=json.load(open(sys.argv[1]))
if "chromosome" in cfg or cfg.get("project", {}).get("application") == "nasq":
    print(Path(sys.argv[2])/"Scripts"/"check_inputs.py")
else:
    print(Path(sys.argv[2])/"Scripts"/"env_check.py")
PYCFG
)"

if [[ -n "${CONDA_ENV}" ]]; then
    if [[ -n "${CONDA_SH}" && -f "${CONDA_SH}" ]]; then
        source "${CONDA_SH}"
    fi
    conda run --no-capture-output -n "${CONDA_ENV}" \
        python "${CHECK_SCRIPT}" --config "${CONFIG}" "$@"
else
    python "${CHECK_SCRIPT}" --config "${CONFIG}" "$@"
fi
