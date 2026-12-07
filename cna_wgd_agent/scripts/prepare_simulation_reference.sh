#!/usr/bin/env bash
# Download ONLY a 37 MB count matrix; no raw reads, images or patient benchmark.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${1:?Usage: prepare_simulation_reference.sh NEW_REFERENCE_DIRECTORY}
mkdir -p "$(dirname -- "$DEST")"
mkdir "$DEST"
DEST=$(cd -- "$DEST" && pwd)
URL=https://cf.10xgenomics.com/samples/spatial-exp/2.0.1/CytAssist_11mm_FFPE_Human_Kidney/CytAssist_11mm_FFPE_Human_Kidney_filtered_feature_bc_matrix.h5
curl --fail --location --retry 2 "$URL" -o "$DEST/filtered_feature_bc_matrix.h5"
echo 'c3867cf9ec407034498c8373441b59724e04d58caa6d62e03b2e8d57bab251fa  filtered_feature_bc_matrix.h5' > "$DEST/source.sha256"
(cd "$DEST" && sha256sum -c source.sha256)
docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
  --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,size=128m \
  -e HOME=/tmp -v "$DEST:/work" -v "$ROOT/scripts/export_simulation_annotation.R:/input/export.R:ro" -w /work \
  sha256:0003b986883391da657fcfebc5f6163cf7261226b626f01c6cfc15125f60a85f Rscript /input/export.R
source "$ROOT/scripts/conda_common.sh"
"$BIOALGO_CONDA" run --no-capture-output -p "$BIOALGO_PREFIX" -- python "$ROOT/scripts/simulation_v2.py" fit \
  --counts "$DEST/filtered_feature_bc_matrix.h5" --annotation "$DEST/copykat_hg38_annotation.tsv" \
  --output "$DEST/profile-v2" --source-url "$URL"
