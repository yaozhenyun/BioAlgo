#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT=${1:?Usage: bash scripts/verify_copykat_environment.sh NEW_OUTPUT_DIRECTORY}
mkdir -p -- "$(dirname -- "$OUTPUT")"
mkdir -- "$OUTPUT"
OUTPUT=$(cd -- "$OUTPUT" && pwd)
IMAGE=$(docker image inspect bioalgo-copykat:1.2.5 --format '{{.Id}}')
printf '%s\n' "$IMAGE" > "$OUTPUT/image-id.txt"
docker image inspect "$IMAGE" > "$OUTPUT/image-inspect.json"
cp -- "$ROOT/scripts/verify_copykat_environment.R" "$OUTPUT/verify.R"
docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
  --cpus 2 --memory 6g --memory-swap 6g --pids-limit 256 \
  --cap-drop ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,nosuid,nodev,size=512m \
  -e HOME=/tmp -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -v "$OUTPUT:/work" -w /work "$IMAGE" \
  sh -c 'cp /opt/r-packages.tsv /work/r-packages.tsv; timeout --signal=TERM --kill-after=30s 3600s Rscript /work/verify.R' \
  2>&1 | tee "$OUTPUT/verification.log"
test -f "$OUTPUT/verification.txt"
grep -qx 'status=passed' "$OUTPUT/verification.txt"
