#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/conda_common.sh"
cd -- "$BIOALGO_ROOT"
eval "$("$BIOALGO_CONDA" shell.bash hook)"
conda activate "$BIOALGO_PREFIX"
python -m bioalgo doctor > runs/wsl_migration_20260921/activated_doctor.json
python -c 'import bioalgo, deepagents, sys; print(sys.executable); print(bioalgo.__file__)'
