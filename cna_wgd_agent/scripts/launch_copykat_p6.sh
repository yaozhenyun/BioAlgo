#!/usr/bin/env bash
set -euo pipefail
RUN=${1:?Usage: launch_copykat_p6.sh PREPARED_RUN_DIRECTORY CONTAINER_NAME}
NAME=${2:?Container name required}
RUN=$(cd -- "$RUN" && pwd)
test -f "$RUN/protocol.json"
test -f "$RUN/input/run.R"
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=$(python "$ROOT/src/bioalgo/copykat_image_identity.py" --bind "$RUN" --source sha256:0003b986883391da657fcfebc5f6163cf7261226b626f01c6cfc15125f60a85f)
mkdir "$RUN/output"
docker create --pull=never --name "$NAME" --network none --read-only \
 --user "$(id -u):$(id -g)" --cpus 2 --memory 6g --memory-swap 8g \
 --pids-limit 256 --cap-drop ALL --security-opt no-new-privileges \
 --tmpfs /tmp:rw,nosuid,nodev,size=512m -e HOME=/tmp \
 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e R_GC_MEM_GROW=0 \
 -v "$RUN/input:/input:ro" -v "$RUN/output:/work" -w /work \
 "$IMAGE" \
 timeout --signal=TERM --kill-after=30s 7200s Rscript /input/run.R \
 > "$RUN/container-id.txt"
cat "$RUN/container-id.txt"
docker inspect "$NAME" > "$RUN/container-start.json"
# Keep the WSL invocation alive until inference exits and persist the real status.
set +e
docker start -a "$NAME" 2>&1 | tee "$RUN/inference.log"
STATUS=${PIPESTATUS[0]}
docker inspect "$NAME" > "$RUN/container-terminal.json"
exit "$STATUS"
