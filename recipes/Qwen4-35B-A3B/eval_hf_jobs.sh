#!/bin/bash
# Evaluate Qwen4-35B-A3B policies on HF Jobs (1x H200). One vLLM serves the base and every listed adapter at runtime
# (launcher_eval.py --eval-lora), as training serves them, on the serve copy prepare_and_launch.py writes on the job:
# merging would need transformers' qwen4_exp in the merge step and write a 70 GB model per checkpoint.
#
#   BENCH     sbp (SWE-bench Pro v2 HARD-51), tbfull (Terminal-Bench 2.1, all 89 tasks) or tb (its 18-task 20% sample,
#             as the Qwen3.8-27B recipe)
#   POLICIES  space-separated `<checkpoint>@<harnesses>`; `base` is the model itself. Default: the base under pi,
#             hermes and opencode
#   THINKING  0 (default, as training) or 1
#   TAG       suffix of the eval/ folders, default <bench>-nothink or <bench>-think
#
#   BUCKET=<you>/<bucket> BENCH=tbfull bash eval_hf_jobs.sh                               the base, three harnesses
#   BUCKET=<you>/<bucket> BENCH=tbfull \
#       POLICIES="/outputs/runs/<run>/checkpoint-50@pi /outputs/runs/<run>/checkpoint-100@pi" bash eval_hf_jobs.sh
#
# Results: /outputs/eval/<policy>_<tag>/ in the bucket. Rerunning the same command evaluates only the pairs with no
# grade yet.
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET=<your user>/<bucket>, the bucket the job mounts on /outputs}"
BENCH="${BENCH:?BENCH=sbp, tbfull or tb}"
POLICIES="${POLICIES:-base@pi,hermes,opencode}"
THINKING="${THINKING:-0}"
MAX_INFLIGHT="${MAX_INFLIGHT:-32}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
JOB_TIMEOUT="${JOB_TIMEOUT:-14h}"
MODEL_REVISION="${MODEL_REVISION:-849378c8db0d4537b7c6731738147378729d8920}"
VLLM_COMMIT="${VLLM_COMMIT:-46e324e5827bcdabe84275a6caef070ba1be84ad}"
SERVE_DIR=/tmp/Qwen4-35B-A3B  # where prepare_and_launch.py writes the serve copy on the job
if [ "$THINKING" = 1 ]; then
    CHAT_KWARGS='{"enable_thinking": true}'; MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-32768}"; MODE=think
else
    CHAT_KWARGS='{"enable_thinking": false}'; MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-8192}"; MODE=nothink
fi
case "$BENCH" in
    sbp)
        TAG="${TAG:-sbp-hard51-$MODE}"
        BENCH_ARGS=(--split harness-hub/swebench-pro-v2-hard51-harbor --n-tasks 51 --sandbox-memory-mb 4096
            --agent-step-limit 100 --agent-timeout 7200)
        ;;
    tbfull)
        TAG="${TAG:-tb21-full-$MODE}"
        BENCH_ARGS=(--split harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb
            --n-tasks 1000 --sandbox-memory-mb 8192 --agent-step-limit 100 --agent-timeout 3600)
        ;;
    tb)
        TAG="${TAG:-tb21-20pct-$MODE}"
        BENCH_ARGS=(--split harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb
            --difficulty easy:1,medium:11,hard:6 --n-tasks 18 --sandbox-memory-mb 8192
            --agent-step-limit 100 --agent-timeout 3600)
        ;;
    *)
        echo "unknown BENCH=$BENCH: sbp, tbfull or tb" >&2
        exit 1
        ;;
esac
read -r -a POLICY_LIST <<< "${POLICIES//base@/$SERVE_DIR@}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"
DEST="hf://buckets/$BUCKET/qwen4"

# What the job reads from the bucket, mounted on /outputs
for f in "$SCRIPTS/launcher_eval.py" "$SCRIPTS/evaluate_harbor.py" "$HERE/prepare_model.py"; do
    hf buckets cp "$f" "$DEST/$(basename "$f")"
done

# `--thinking` keeps vLLM's chat-template default, which --default-chat-template-kwargs sets for every request
hf jobs uv run --detach \
    --flavor h200 --image huggingface/trl --secrets HF_TOKEN --timeout "$JOB_TIMEOUT" \
    --volume "hf://buckets/$BUCKET:/outputs" \
    "$HERE/prepare_and_launch.py" -- \
    --scripts /outputs/qwen4 --launcher eval --revision "$MODEL_REVISION" --serve-dir "$SERVE_DIR" \
    --data-root /outputs --vllm-commit "$VLLM_COMMIT" \
    --eval-lora --eval-checkpoints "${POLICY_LIST[@]}" --eval-tag "$TAG" "${BENCH_ARGS[@]}" \
    --sandbox hf-sandbox --expose gradio --max-inflight "$MAX_INFLIGHT" --max-model-len "$MAX_MODEL_LEN" \
    --vllm-device 0 \
    --tool-call-parser qwen3_xml --reasoning-parser qwen3 --thinking --max-output-tokens "$MAX_OUTPUT_TOKENS" \
    --vllm-extra-args="--max-num-seqs $((2 * MAX_INFLIGHT)) --lora-target-modules q_proj k_proj v_proj o_proj --default-chat-template-kwargs '$CHAT_KWARGS'"
