#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/conda_common.sh"
[[ -x "$BIOALGO_PREFIX/bin/python" && -f "$BIOALGO_OWNER" && "$(cat "$BIOALGO_OWNER")" == "$BIOALGO_ROOT" ]] || {
    echo 'Run scripts/setup_wsl_conda.sh first; dedicated project environment is unavailable.' >&2
    exit 1
}
cd -- "$BIOALGO_ROOT"
exec "$BIOALGO_CONDA" run --no-capture-output -p "$BIOALGO_PREFIX" -- python scripts/verify_frozen_assets.py "$@"
