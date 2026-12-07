#!/usr/bin/env bash
# Install as /opt/bioalgo/runtime/python.sh.
set -euo pipefail
BIOALGO_RUNTIME_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
BIOALGO_SERVER_ROOT="$(dirname -- "$BIOALGO_RUNTIME_ROOT")"
BIOALGO_PROJECT_ROOT="$(cd -- "$BIOALGO_RUNTIME_ROOT/../cna_wgd_agent" && pwd -P)"
BIOALGO_PACKED_PREFIX="$BIOALGO_RUNTIME_ROOT/envs/cna_wgd_agent"
[[ $(id -u) != 0 ]] || { echo 'Use the ordinary project owner.' >&2; exit 1; }
[[ -x "$BIOALGO_PACKED_PREFIX/bin/python" && -f "$BIOALGO_PACKED_PREFIX/.bioalgo-project" ]] || { echo 'Packed project environment is unavailable.' >&2; exit 1; }
[[ "$(cat "$BIOALGO_PACKED_PREFIX/.bioalgo-project")" == "$BIOALGO_PROJECT_ROOT" ]] || { echo 'Project ownership marker does not match.' >&2; exit 1; }
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="$BIOALGO_RUNTIME_ROOT/cache/pycache"
export TMPDIR="$BIOALGO_RUNTIME_ROOT/tmp"
export MPLCONFIGDIR="$BIOALGO_RUNTIME_ROOT/cache/matplotlib"
export BIOALGO_LEGACY_EXTERNAL_RUNS_ROOT="$BIOALGO_SERVER_ROOT/external_runs/cna_wgd_agent"
export BIOALGO_LEGACY_SPATIAL_ROOT="$BIOALGO_SERVER_ROOT/external_inputs/cscc_spatial/spatial_RNA"
export BIOALGO_IMAGE_PROOFS="$BIOALGO_SERVER_ROOT/runtime/receipts/docker-image-proofs.json"
mkdir -p -- "$PYTHONPYCACHEPREFIX" "$TMPDIR" "$MPLCONFIGDIR"
export CONDA_PREFIX="$BIOALGO_PACKED_PREFIX"
export CONDA_DEFAULT_ENV=cna_wgd_agent
export PATH="$BIOALGO_PACKED_PREFIX/bin:$PATH"
cd -- "$BIOALGO_PROJECT_ROOT"
exec "$BIOALGO_PACKED_PREFIX/bin/python" "$@"
