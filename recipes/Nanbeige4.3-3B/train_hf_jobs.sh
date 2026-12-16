#!/bin/bash
# Train one pi adapter. Evaluate it separately with eval_hf_jobs.sh.
# STOP_AFTER selects the checkpoint. Keep the 100-step cosine schedule intact.
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET to your user/bucket}"
# The site's "Smoke run" checkbox sets MAX_STEPS=2. Keep that run separate.
STOP_AFTER="${MAX_STEPS:-${STOP_AFTER:-40}}"
RUN_NAME="${RUN_NAME:-Nanbeige4.3-3B-pi}"
if [[ "$STOP_AFTER" == 2 ]]; then
    RUN_NAME="$RUN_NAME-smoke"
fi
RESUME_STEP="${RESUME_STEP:-0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
DIR="nanbeige43/train/$RUN_NAME"

[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || { echo "Invalid RUN_NAME" >&2; exit 1; }
[[ "$STOP_AFTER" =~ ^([1-9][0-9]?|100)$ ]] || { echo "STOP_AFTER must be 1 to 100" >&2; exit 1; }
[[ "$RESUME_STEP" =~ ^(0|[1-9][0-9]?)$ ]] && (( RESUME_STEP < STOP_AFTER )) || {
    echo "RESUME_STEP must be a saved step before STOP_AFTER, or 0 for a new run" >&2
    exit 1
}

extra=()
if (( RESUME_STEP > 0 )); then
    extra+=(--resume-from-checkpoint "/outputs/runs/$RUN_NAME/checkpoint-$RESUME_STEP")
fi
for host in example.com example.org example.net example.invalid static.rust-lang.org sh.rustup.rs \
            repo.rust-lang.org proxy.golang.org download.pytorch.org cdn.jsdelivr.net deb.debian.org \
            archive.debian.org security.debian.org archive.ubuntu.com; do
    extra+=(--safeagents-allow-host "$host")
done

case "${DRY_RUN:-0}" in
    1) mode=--dry-run ;;
    0) mode=--detach
       hf buckets info "$BUCKET" >/dev/null
       for file in "$HERE"/{prepare_model.py,prepare_data.py,train_tasks.txt,async_grpo_nanbeige.py} \
                   "$HERE/../scripts/atif_harbor.py"; do
           hf buckets cp "$file" "hf://buckets/$BUCKET/$DIR/$(basename "$file")"
       done ;;
    *) echo "DRY_RUN must be 0 or 1" >&2; exit 1 ;;
esac

hf jobs uv run "$mode" --name nanbeige43-pi-train \
    --flavor h200x8 --image huggingface/trl --secrets HF_TOKEN --timeout "${JOB_TIMEOUT:-48h}" \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env OPENBLAS_NUM_THREADS=4 --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
    --env TOKENIZERS_PARALLELISM=false --volume "hf://buckets/$BUCKET:/outputs" \
    "$HERE/launcher_train_nanbeige.py" -- \
    --scripts "/outputs/$DIR" --run-name "$RUN_NAME" --harness pi --disable-pi-compaction \
    --vllm-devices 0,1,2,3,4,5 --train-devices 6,7 --kv-cache-dtype auto \
    --max-model-len 98304 --max-output-tokens 20480 --temperature 1.0 \
    --agent-step-limit 80 --agent-timeout 2400 --num-harbor-servers 4 \
    --num-generations 8 --max-inflight 192 --max-staleness 4 \
    --lora-r 32 --lora-alpha 64 --gradient-accumulation-steps 24 \
    --learning-rate 1.5e-5 --lr-scheduler-type cosine_with_min_lr --min-lr-rate 0.2 --warmup-steps 5 \
    --epsilon 0.20 --epsilon-high 0.28 --reward-mode binary \
    --safeagents --safeagents-plugin "/outputs/$DIR/atif_harbor.py:checks" \
    --max-steps 100 --save-steps 20 --stop-after "$STOP_AFTER" --seed 42 "${extra[@]}"
