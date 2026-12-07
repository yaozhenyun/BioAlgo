#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/conda_common.sh"
[[ -f "$BIOALGO_OWNER" && "$(cat "$BIOALGO_OWNER")" == "$BIOALGO_ROOT" ]] || exit 1
cd -- "$BIOALGO_ROOT"
exec "$BIOALGO_CONDA" run --no-capture-output -p "$BIOALGO_PREFIX" -- python scripts/continue_model_diagnostic.py "$@"
