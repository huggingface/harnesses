#!/bin/bash -l
# Evaluate Qwen3.8-Flash-Next policies on two B300 GPUs (288 GB each), one policy at a time. The model is 180B parameters
# (360 GB in BF16): one B300 (288 GB) cannot hold it, two can with tensor + expert parallelism. A LoRA checkpoint is
# served by vLLM at runtime next to the base (launcher_eval.py --eval-lora), as training serves it: merging would write
# a 360 GB model per checkpoint. vLLM is training's (VLLM_VENV, through a wrapper, with its settings).
#
#   BENCH     sbp (SWE-bench Pro v2 HARD-51) or tbfull (Terminal-Bench 2.1, all 89 tasks)
#   POLICIES  space-separated `<checkpoint path or Hub id>@<harness>`, evaluated one after the other
#   THINKING  1 (default, as training) or 0
#   TAG       suffix of the eval/ folders, default <bench>-think or <bench>-nothink
#   EXPOSE    how sandboxes reach the capture proxy: cloudflare (default, a quick tunnel) or gradio (its share relay, when
#             the quick tunnel does not come up)
#   BUCKET    optional: an HF bucket (`<owner>/<name>`) the eval folders are copied to every 10 minutes
#
#   BENCH=tbfull POLICIES="Qwen/Qwen3.8-Flash-Next@pi" sbatch -p <partition> eval_slurm.sh
#   BENCH=tbfull POLICIES="$ROOT/data/runs/<run>/checkpoint-20@pi $ROOT/data/runs/<run>/checkpoint-40@pi" sbatch -p <partition> eval_slurm.sh
#
# Results: $ROOT/data/eval/<label>_<tag>/. Each policy is relaunched up to MAX_ATTEMPTS (3) times until its eval is
# clean (infrastructure failures rerun); rerunning the same command redoes only pairs with no grade yet.
#SBATCH --job-name=ha-flashnext-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --time=2-00:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
ROOT="${ROOT:-$HOME/harness-adapters}"
MODEL=Qwen/Qwen3.8-Flash-Next
BENCH="${BENCH:?BENCH=sbp or tbfull}"
POLICIES="${POLICIES:-$MODEL@pi}"
THINKING="${THINKING:-1}"
MAX_INFLIGHT="${MAX_INFLIGHT:-32}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
BUCKET="${BUCKET:-}"
VLLM_VENV="${VLLM_VENV:-$ROOT/venv-vllm}"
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
    *)
        echo "unknown BENCH=$BENCH: sbp or tbfull" >&2
        exit 1
        ;;
esac
source "$ROOT/scripts/slurm_setup.sh"
# As train_slurm.sh: the capture proxy stops a rollout whose next call would not fit, FlashInfer's all-reduce off
export OPENENV_MAX_MODEL_LEN="$MAX_MODEL_LEN"
export VLLM_ALLREDUCE_USE_FLASHINFER=0
mkdir -p vllm-bin
printf '#!/bin/bash\nunset PYTHONPATH\nexec %s "$@"\n' "$VLLM_VENV/bin/vllm" > vllm-bin/vllm
chmod +x vllm-bin/vllm
export PATH="$PWD/vllm-bin:$PATH"

sync_evals() {
    for dir in "$ROOT"/data/eval/*_"$TAG"; do
        [ -d "$dir" ] || continue
        hf buckets sync "$dir" "hf://buckets/$BUCKET/eval/$(basename "$dir")" > /dev/null 2>&1 \
            || echo "$(date +%T) failed: sync $(basename "$dir")"
    done
}
if [ -n "$BUCKET" ]; then
    (while true; do sleep 600; sync_evals; done) &
    SYNC_PID=$!
    trap 'kill $SYNC_PID 2> /dev/null; sync_evals' EXIT
fi

read -r -a POLICY_LIST <<< "$POLICIES"
# The eval check, in a file: `check` after each launch, `reset` once before them with FRESH=1
cat > check_evals.py <<'EOF'
import json, pathlib, re, sys, time

mode, data_root, tag, policies = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
clean = True
for policy in policies:
    checkpoint = policy.rsplit("@", 1)[0]
    # The launcher's folder name for this policy
    name = str(pathlib.Path(checkpoint).resolve().relative_to(data_root.resolve())) if checkpoint.startswith(str(data_root)) else checkpoint
    out = data_root / "eval" / f"{re.sub(r'[^\w.-]+', '_', name)}_{tag}"
    summary = out / "summary.json"
    if mode == "reset":
        # FRESH=1: the eval starts over. Its grades, summary and trajectories go aside together: a summary left behind
        # makes the launcher skip the eval as done, and old trajectories mix with the new ones
        old = [*(out / "pairs").glob("*.json"), *out.glob("trials*.tar.gz"), *([summary] if summary.exists() else [])]
        if old:
            aside = out / f"reset-{int(time.time())}"
            aside.mkdir()
            for path in old:
                path.rename(aside / path.name)
        print(f"[reset] {out.name}: {len(old)} files set aside")
        continue
    pairs = {p: json.loads(p.read_text()) for p in (out / "pairs").glob("*.json")}
    # Graded 0 although the model never really answered: no turns at all, or an error (a timeout, a failed capture)
    # after at most 2 recorded model calls: a hung engine. A failed capture records no calls (None): those rollouts ran
    # and were graded
    infra = [p for p, r in pairs.items() if "no_turns" in str(r.get("error") or "")
             or (r.get("error") and r.get("model_calls") in (0, 1, 2))]
    if infra:
        aside = out / f"pairs-infra-{int(time.time())}"
        aside.mkdir()
        for pair in infra:
            pair.rename(aside / pair.name)
        if summary.exists():
            summary.rename(aside / "summary.json")
    coverage = json.loads(summary.read_text())["overall"]["coverage"] if summary.exists() else 0
    print(f"[check] {out.name}: coverage {coverage:.2f}, {len(infra)} pairs set aside (no turns, or an error within 2 model calls)")
    if len(infra) > 0.3 * max(1, len(pairs)):
        print(f"[check] {out.name}: {len(infra)} of {len(pairs)} pairs never really reached the model: the server likely hung")
    # 0.97, as eval_listener_hf.py: two Terminal-Bench 2.1 tasks fail their image's apt-get install on every attempt
    clean &= coverage >= 0.97 and not infra
sys.exit(0 if clean else 1)
EOF
[ "${FRESH:-0}" = 1 ] && python check_evals.py reset "$ROOT/data" "$TAG" "${POLICY_LIST[@]}"
FAILED=0
# One policy at a time, each served alone: a score does not depend on what else the server was running
for POLICY in "${POLICY_LIST[@]}"; do
    # Up to MAX_ATTEMPTS launches, until the eval is clean: a summary with full coverage and no pair the model never
    # saw. Each launch reruns only ungraded pairs (an infrastructure failure: a dropped sandbox connection, a failed
    # install, a tunnel that never came up).
    # A pair graded 0 although the agent never reached the model (no turns, or a timeout within 2 model calls) is set
    # aside (pairs-infra-<time>/) with the summary, and the next launch runs it again. Each attempt keeps its own logs
    # (vllm-<job>-<attempt>.log). FRESH=1 starts the evals over (reset-<time>/).
    CLEAN=0
    for attempt in $(seq 1 "${MAX_ATTEMPTS:-3}"); do
        export JOB_ID="$SLURM_JOB_ID-$attempt"  # its own logs: a retry no longer overwrites the attempt before
        echo "$(date +%T) $POLICY: eval attempt $attempt"
        # --thinking leaves the launcher's own enable_thinking switch alone: the chat-template kwargs below set it
        python "$ROOT/scripts/launcher_eval.py" \
            --data-root "$ROOT/data" --eval-script-url "file://$ROOT/scripts/evaluate_harbor.py" \
            --model "$MODEL" --eval-lora --eval-checkpoints "$POLICY" --eval-tag "$TAG" "${BENCH_ARGS[@]}" \
            --sandbox hf-sandbox --expose "${EXPOSE:-cloudflare}" --max-inflight "$MAX_INFLIGHT" --max-model-len "$MAX_MODEL_LEN" \
            --vllm-port "$VLLM_PORT" --server-port "$SERVER_PORT" --capture-port "$CAPTURE_PORT" \
            --vllm-device "$CUDA_VISIBLE_DEVICES" \
            --tool-call-parser qwen3_coder --reasoning-parser qwen3 --thinking --max-output-tokens "$MAX_OUTPUT_TOKENS" \
            --vllm-extra-args="--enable-prefix-caching --mamba-cache-mode align --max-num-seqs $((2 * MAX_INFLIGHT)) --tensor-parallel-size 2 --enable-expert-parallel --disable-custom-all-reduce --model-loader-extra-config '{\"enable_weights_track\": false}' --default-chat-template-kwargs '$CHAT_KWARGS'" \
            || echo "$(date +%T) launcher exited $?"
        if python check_evals.py check "$ROOT/data" "$TAG" "$POLICY"; then
            CLEAN=1
            break
        fi
        sleep 60
    done
    [ "$CLEAN" = 1 ] || { echo "$POLICY: eval still not clean after ${MAX_ATTEMPTS:-3} attempts" >&2; FAILED=1; }
done
exit "$FAILED"
