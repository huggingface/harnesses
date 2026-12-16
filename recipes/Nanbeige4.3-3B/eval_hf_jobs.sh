#!/bin/bash
# Evaluate one policy on one benchmark. Each task stays on the same GPU for all turns.
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET to your user/bucket}"
RUN_NAME="${RUN_NAME:-Nanbeige4.3-3B-pi}"
BENCH="${BENCH:-tbfull}"
CHECKPOINT="${CHECKPOINT:-base}"
HERE="$(cd "$(dirname "$0")" && pwd)"
DIR="nanbeige43/eval/$RUN_NAME"

[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || { echo "Invalid RUN_NAME" >&2; exit 1; }
case "$BENCH" in
    tbfull|sbp) ;;
    *) echo "BENCH must be tbfull or sbp" >&2; exit 1 ;;
esac
case "$CHECKPOINT" in
    base|adapter) policy="$CHECKPOINT" ;;
    [1-9]|[1-9][0-9]|100) policy="/outputs/runs/$RUN_NAME/checkpoint-$CHECKPOINT" ;;
    *) echo "CHECKPOINT must be base, adapter or a step (1 to 100)" >&2; exit 1 ;;
esac

case "${DRY_RUN:-0}" in
    1) mode=--dry-run ;;
    0) mode=--detach
       hf buckets info "$BUCKET" >/dev/null
       # Check access before reserving GPUs. The public baseline needs neither private repo.
       if [[ "$CHECKPOINT" == adapter ]]; then
           hf models info harness-hub/Nanbeige4.3-3B-pi-adapted >/dev/null
       elif [[ "$CHECKPOINT" != base ]]; then
           hf buckets list --quiet "hf://buckets/$BUCKET/runs/$RUN_NAME/checkpoint-$CHECKPOINT" \
               | grep '/adapter_model[.]safetensors$' >/dev/null || {
               echo "No adapter found for $RUN_NAME at step $CHECKPOINT" >&2
               exit 1
           }
       fi
       if [[ "$BENCH" == sbp ]]; then
           hf datasets info burtenshaw/swebench-pro-v2-hard51-harbor >/dev/null
       fi
       for file in "$HERE"/{prepare_model.py,launcher_train_nanbeige.py} "$HERE/../scripts/evaluate_harbor.py"; do
           hf buckets cp "$file" "hf://buckets/$BUCKET/$DIR/$(basename "$file")"
       done ;;
    *) echo "DRY_RUN must be 0 or 1" >&2; exit 1 ;;
esac

hf jobs uv run "$mode" --name "nanbeige43-pi-$BENCH-$CHECKPOINT" \
    --flavor h200x4 --image huggingface/trl --secrets HF_TOKEN --timeout "${JOB_TIMEOUT:-8h}" \
    --volume "hf://buckets/$BUCKET:/outputs" \
    "$HERE/launcher_eval_nanbeige.py" -- \
    --scripts "/outputs/$DIR" --run-name "$RUN_NAME" --harness pi \
    --checkpoint "$policy" --benches "$BENCH" --concurrency 32 \
    --kv-cache-dtype auto --max-model-len 131072 --max-output-tokens 20480 \
    --temperature 1.0 --top-p 1.0 --agent-step-limit 100 --tb21-timeout 7200 --sbp-timeout 7200
