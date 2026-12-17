#!/bin/bash
# Source after uv sync. Keep the model on the same host as the blind clients.
set -euo pipefail
umask 077
gpu_started=$SECONDS
export ATLAS_REVIEW_PATH="$AM_LOCAL/review"
mkdir -p "$ATLAS_REVIEW_PATH"
test ! -e "$ATLAS_REVIEW_PATH/qualified.json"
test ! -e "$ATLAS_REVIEW_PATH/port"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
(
 unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
 exec python -u -m cloud.gpu_server
) >"$ATLAS_REVIEW_PATH/server.log" 2>&1 &
judge=$!
trap 'kill "$judge" 2>/dev/null || true' EXIT
gpu_ready=0
for step in {1..420}; do
  if ! kill -0 "$judge" 2>/dev/null; then break; fi
  if test "$step" -eq 11; then
    grep '^CUDA binary verified' "$ATLAS_REVIEW_PATH/server.log" || true
  fi
  if test -s "$ATLAS_REVIEW_PATH/port" && curl --max-time 3 -fsS "http://127.0.0.1:$(cat "$ATLAS_REVIEW_PATH/port")/health" 2>/dev/null | grep -q '"ok"'; then
    gpu_ready=1
    break
  fi
  sleep 2
done
if test "$gpu_ready" != 1; then
  grep -Ei 'error|failed|not found|runtime|cuda|glibc|fatal|version|memory' "$ATLAS_REVIEW_PATH/server.log" | tail -12 | sed -E 's#https?://[^ ]+#URL#g' | cut -c1-200
  exit 1
fi
echo "GPU reviewer loaded after $((SECONDS-gpu_started)) seconds. Calibrating six independent slots."
(
 unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
 python -u -m cloud.gpu_validate
)
test -s "$ATLAS_REVIEW_PATH/qualified.json"
