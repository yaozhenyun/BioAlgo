#!/usr/bin/env bash
# Install as /opt/bioalgo/runtime/bioalgo.sh.
set -euo pipefail
if [[ "${1:-}" == knowledge ]]; then
  shift
  exec bash "/opt/bioalgo/runtime/python.sh" -I -B /opt/bioalgo/runtime/releases/cna-wgd-admission-feedback-v112/knowledge_cli.py "$@"
fi
if [[ "${1:-}" == studio-start ]]; then
  shift
  exec bash "$(dirname -- "${BASH_SOURCE[0]}")/python.sh" -I -B /opt/bioalgo/runtime/releases/cna-wgd-admission-feedback-v112/studio/start_cli.py "$@"
fi
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/python.sh" -m bioalgo "$@"
