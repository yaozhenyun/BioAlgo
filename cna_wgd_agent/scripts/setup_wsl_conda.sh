#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/conda_common.sh"
[[ $(id -u) != 0 ]] || { echo 'Run as the ordinary Linux user, not root.' >&2; exit 1; }
if [[ -e "$BIOALGO_PREFIX" ]]; then
    [[ -f "$BIOALGO_OWNER" && "$(cat "$BIOALGO_OWNER")" == "$BIOALGO_ROOT" ]] || { echo 'Existing environment has no matching project ownership marker; refusing to modify it.' >&2; exit 1; }
else
    "$BIOALGO_CONDA" create --yes --prefix "$BIOALGO_PREFIX" python=3.12 pip
    printf '%s\n' "$BIOALGO_ROOT" > "$BIOALGO_OWNER"
fi
cd -- "$BIOALGO_ROOT"
lock=requirements-linux.lock.txt
[[ -f "$lock" ]] || lock=requirements.lock.txt
"$BIOALGO_PREFIX/bin/python" -m pip install -r "$lock"
"$BIOALGO_PREFIX/bin/python" -m pip install --no-build-isolation -e '.[test]'
"$BIOALGO_PREFIX/bin/python" -m pip check
printf 'Ready: %s\n' "$BIOALGO_PREFIX/bin/python"
