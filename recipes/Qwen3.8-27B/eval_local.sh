#!/bin/bash
# Evaluate Qwen3.8-27B policies on one local GPU (H200 or B200 class), with `uv run`. Results land in
# $DATA_ROOT/eval/. Same settings as eval_hf_jobs.sh; not run locally yet.
#
#   BENCH=sbp|tb|s800 each LoRA checkpoint merged into the base and served alone, one at a time.
#                     POLICIES: `<checkpoint path or Hub id>@<harnesses>`, space-separated
#   BENCH=automationbench
#                     Zapier AutomationBench with its own agent loop (no sandboxes): one vLLM serves the base and every
#                     adapter (eval_automationbench.py). CHECKPOINTS: `base` and/or checkpoint paths, space-separated
#
#   BENCH=sbp POLICIES="Qwen/Qwen3.8-27B@pi,hermes,opencode" bash eval_local.sh
#   BENCH=automationbench CHECKPOINTS="base $PWD/outputs/runs/<run>/checkpoint-50" bash eval_local.sh
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-$PWD/outputs}"
BENCH="${BENCH:?BENCH=sbp, tb, s800 or automationbench}"
# scale800 held-out: the tasks of the repositories left out of training (all of them), with training's own agent limits,
# since it measures what training produced. Set S800_HELDOUT to the held-out dataset, pinned like the training one.
S800_HELDOUT="${S800_HELDOUT:-harness-hub/scale800-heldout-harbor}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}"
export JOB_ID="${JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}"

if [ "$BENCH" = automationbench ]; then
    CHECKPOINTS="${CHECKPOINTS:-base}"
    read -r -a CHECKPOINT_LIST <<< "$CHECKPOINTS"
    # Resumable: a run stopped early keeps every finished chunk, and the same command runs only the rest.
    # 10 tasks per domain (60), the size of the base's eval: a checkpoint is only comparable with a
    # base run on the same tasks
    uv run "$HERE/eval_automationbench.py" \
        --data-root "$DATA_ROOT" \
        --model Qwen/Qwen3.8-27B --checkpoints "${CHECKPOINT_LIST[@]}" --per-domain "${PER_DOMAIN:-10}" \
        --vllm-extra-args="--language-model-only --max-num-seqs 64"
    exit 0
fi

POLICIES="${POLICIES:?POLICIES=\"<checkpoint>@<harness> ...\"}"
case "$BENCH" in
    sbp)
        TAG="${TAG:-sbp-hard51-solo}"
        BENCH_ARGS=(--split harness-hub/swebench-pro-v2-hard51-harbor --n-tasks 51 --sandbox-memory-mb 4096
            --agent-step-limit 100 --agent-timeout 7200)
        ;;
    tb)
        TAG="${TAG:-tb21-20pct-solo}"
        BENCH_ARGS=(--split harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb
            --difficulty easy:1,medium:11,hard:6 --n-tasks 18 --sandbox-memory-mb 8192
            --agent-step-limit 100 --agent-timeout 3600)
        ;;
    s800)
        TAG="${TAG:-s800-heldout-solo}"
        BENCH_ARGS=(--split "$S800_HELDOUT" --n-tasks 1000 --sandbox-memory-mb 8192
            --agent-step-limit 50 --agent-timeout 1800)
        ;;
    *)
        echo "unknown BENCH=$BENCH: sbp, tb, s800 or automationbench" >&2
        exit 1
        ;;
esac
read -r -a POLICY_LIST <<< "$POLICIES"

uv run "$SCRIPTS/launcher_eval.py" \
    --data-root "$DATA_ROOT" --eval-script-url "file://$SCRIPTS/evaluate_harbor.py" \
    --model Qwen/Qwen3.8-27B --eval-checkpoints "${POLICY_LIST[@]}" --eval-tag "$TAG" "${BENCH_ARGS[@]}" \
    --sandbox hf-sandbox --expose gradio --max-inflight 32 --max-model-len 131072 \
    --vllm-device 0 \
    --tool-call-parser qwen3_xml --reasoning-parser qwen3 --no-responses-thinking \
    --vllm-extra-args="--max-num-seqs 64 --enable-prefix-caching --mamba-cache-mode align"
