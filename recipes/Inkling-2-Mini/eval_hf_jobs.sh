#!/bin/bash
# Evaluate chosen Inkling 2 Mini checkpoints side by side on HF Jobs, one h200 job each, with eval_listener_hf.py's
# staging and retries: results in a couple of hours instead of the scheduled listener's one checkpoint at a time.
#
#   EVALS   space-separated `<run folder glob part>@<harness>:<step or base>`
#   EFFORT  none (default, the no-think runs), default (the thinking run) or a level (max for DeepSeek Harness, as the
#           harness-leaderboard runs Inkling 2 Mini); one effort per call
#   BENCH   tbfull (default) or sbp
#   TEMPERATURE  sampling temperature (default 0.8, the earlier evals'; 1.0 as in training gets its own folders)
#   EXTRA   more eval_listener_hf.py options, e.g. "--n-tasks 10 --tag-suffix smoke"
#   TIMEOUT the job's time limit (default 8h)
#
#   EVALS="pi@pi:base hermes@hermes:base" bash eval_hf_jobs.sh                   the base under each harness
#   EVALS="pi-run@pi:base pi-run@pi:60 hermes-run@hermes:50" bash eval_hf_jobs.sh
#   EFFORT=high EVALS="codex-run@codex:200" bash eval_hf_jobs.sh
#   EFFORT=max EVALS="dsh@deepseek-harness:base" EXTRA="--n-tasks 10 --tag-suffix smoke" bash eval_hf_jobs.sh
#
# The checkpoints come from the bucket's runs/, which the cluster's sync_live.sh fills. Pause the listener schedules
# meanwhile (hf jobs scheduled suspend <id>): one could pick the same policy and write the same folder.
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET=<your user>/<bucket>, the bucket the job mounts on /outputs}"
BENCH="${BENCH:-tbfull}"
EFFORT="${EFFORT:-none}"
TEMPERATURE="${TEMPERATURE:-0.8}"
EVALS="${EVALS:?EVALS=\"<run part>@<harness>:<step or base> ...\"}"
EXTRA="${EXTRA:-}"
TIMEOUT="${TIMEOUT:-8h}"
VLLM_COMMIT="${VLLM_COMMIT:-b976fff86af82c559b19aa676f52ea193eb0c188}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"
read -r -a EXTRA_ARGS <<< "$EXTRA"

hf buckets cp "$SCRIPTS/launcher_eval.py" "hf://buckets/$BUCKET/launcher_eval.py"
hf buckets cp "$SCRIPTS/evaluate_harbor.py" "hf://buckets/$BUCKET/evaluate_harbor.py"
for entry in $EVALS; do
    run="${entry%:*}"
    step="${entry##*:}"
    hf jobs uv run --detach \
        --flavor h200 --image huggingface/trl --secrets HF_TOKEN --timeout "$TIMEOUT" \
        --label "name=inkling-eval-${run%@*}-$step-effort-$EFFORT-temp${TEMPERATURE//./p}" \
        --volume "hf://buckets/$BUCKET:/outputs" \
        "$HERE/eval_listener_hf.py" \
        --bench "$BENCH" --runs "$run" --effort "$EFFORT" --temperature "$TEMPERATURE" --checkpoint "$step" --vllm-commit "$VLLM_COMMIT" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
done
