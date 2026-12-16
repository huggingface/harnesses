#!/bin/bash
# Schedule the Inkling 2 Mini checkpoint listener on HF Jobs: every hour, one h200 job (never two at once) evaluates the
# newest training checkpoint not yet evaluated, with infrastructure failures retried (eval_listener_hf.py).
#
# The checkpoints come from the bucket's runs/, where the training job saves each run's new adapters.
#
#   BENCHES   tbfull and sbp (default), evaluated together on one vLLM a round, or one of them
#   RUNS      space-separated `<run folder glob part>@<harness>`, required
#   EFFORT    none (default, as the effort-none runs trained), default, or a level (high, as the released adapters)
#   EVERY     evaluate checkpoints whose step is a multiple of this, default 10
#
#   RUNS="pi-run@pi hermes-run@hermes" bash eval_listener_hf.sh
#   EFFORT=high RUNS="codex-run@codex" bash eval_listener_hf.sh                    a run at effort high
#   hf jobs scheduled ps; hf jobs scheduled suspend <id>; hf jobs scheduled delete <id>
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET=<your user>/<bucket>, the bucket the job mounts on /outputs}"
BENCHES="${BENCHES:-tbfull sbp}"
RUNS="${RUNS:?RUNS=\"<run folder part>@<harness> ...\", e.g. pi-run@pi}"
EFFORT="${EFFORT:-none}"
EVERY="${EVERY:-10}"
SCHEDULE="${SCHEDULE:-0 * * * *}"
TIMEOUT="${TIMEOUT:-8h}"
NAME="${NAME:-inkling-listen-${BENCHES// /-}-effort-$EFFORT}"
LISTENER_EXTRA="${LISTENER_EXTRA:-}"  # e.g. --no-base  # every hour, as a CRON expression: the server refused the keyword `hourly`
# The nightly of train_hf_jobs.sh, which served Inkling 2 Mini with runtime LoRA
VLLM_COMMIT="${VLLM_COMMIT:-b976fff86af82c559b19aa676f52ea193eb0c188}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"
read -r -a RUN_LIST <<< "$RUNS"
read -r -a BENCH_LIST <<< "$BENCHES"

# The job runs launcher_eval.py, which reads the eval client, from the bucket mounted on /outputs
hf buckets cp "$SCRIPTS/launcher_eval.py" "hf://buckets/$BUCKET/launcher_eval.py"
hf buckets cp "$SCRIPTS/evaluate_harbor.py" "hf://buckets/$BUCKET/evaluate_harbor.py"

# 8 h by default (TIMEOUT): a SWE-bench Pro eval (2 h per task at most) and its retries
hf jobs scheduled uv run --no-concurrency \
    --flavor h200 --image huggingface/trl --secrets HF_TOKEN --timeout "$TIMEOUT" \
    --name "$NAME" \
    --volume "hf://buckets/$BUCKET:/outputs" \
    "$SCHEDULE" "$HERE/eval_listener_hf.py" \
    --bench "${BENCH_LIST[@]}" --runs "${RUN_LIST[@]}" --effort "$EFFORT" --every "$EVERY" --vllm-commit "$VLLM_COMMIT" $LISTENER_EXTRA
