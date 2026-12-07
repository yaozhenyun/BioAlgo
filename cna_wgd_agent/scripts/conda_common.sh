#!/usr/bin/env bash
# Sourced by project launchers; no persistent shell configuration changes.
set -euo pipefail
BIOALGO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ "$(uname -s)" == Linux ]] || { echo 'Linux/WSL is required.' >&2; exit 1; }
BIOALGO_CONDA="${BIOALGO_CONDA_EXE:-${CONDA_EXE:-}}"
if [[ -z "$BIOALGO_CONDA" ]]; then
    BIOALGO_CONDA="$(type -P conda || true)"
fi
if [[ -z "$BIOALGO_CONDA" ]]; then
    for candidate in "$HOME/miniconda3/bin/conda" "$HOME/miniforge3/bin/conda" "$HOME/anaconda3/bin/conda" /opt/conda/bin/conda; do
        if [[ -x "$candidate" ]]; then BIOALGO_CONDA="$candidate"; break; fi
    done
fi
[[ -x "$BIOALGO_CONDA" && "$BIOALGO_CONDA" != /mnt/* && "$BIOALGO_CONDA" != *.exe ]] || { echo 'Linux Conda not found; set BIOALGO_CONDA_EXE to its Linux executable.' >&2; exit 1; }
BIOALGO_CONDA_BASE="$("$BIOALGO_CONDA" info --base)"
BIOALGO_ENV_NAME="${BIOALGO_ENV_NAME:-cna_wgd_agent}"
[[ "$BIOALGO_ENV_NAME" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid environment name' >&2; exit 1; }
BIOALGO_PREFIX="$BIOALGO_CONDA_BASE/envs/$BIOALGO_ENV_NAME"
BIOALGO_OWNER="$BIOALGO_PREFIX/.bioalgo-project"
