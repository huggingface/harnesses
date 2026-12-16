# Node setup shared by the harness-adapters SLURM scripts (sourced, not run).
#
# Expects ROOT (default $HOME/harness-adapters) to hold, from the one-time setup in the recipe's README:
#   $ROOT/scripts/   this folder          $ROOT/venv     the launcher's dependencies (python, not `uv run`)
#   $ROOT/data/      runs, evals and the prepared-tasks archives
# Sets VLLM_PORT, SERVER_PORT and CAPTURE_PORT for the launcher, and cds into a node-local working directory.

ROOT="${ROOT:-$HOME/harness-adapters}"

# The job's own id names its folders (logs/<id>, runs/<model>-<harness>-<id>-...), as HF_JOB_ID does on HF Jobs
export JOB_ID="$SLURM_JOB_ID"
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}"  # also what the HF sandboxes run under
# The model's Hub cache: vLLM and the trainers each read the weights at start, so node-local disk is faster
export HF_HUB_CACHE="${HF_HUB_CACHE:-$ROOT/hf-hub}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# A process that dies in native code prints its stack instead of nothing
export PYTHONFAULTHANDLER=1

# Run from node-local disk: the launcher writes the tasks (hundreds of folders of small files, served all run long) and
# the training script under the working directory. What must last (checkpoints, logs, the prepared-tasks archive) goes
# under --data-root ($ROOT/data).
WORK="${TMPDIR:-/tmp}/harness-adapters-$SLURM_JOB_ID"
mkdir -p "$WORK"
cd "$WORK"
# Compile caches on node-local disk too: on a shared home, processes compiling the same kernels at once lose files to
# each other ("Failed to run autotuning code block: CUDA driver error: file not found")
export TRITON_CACHE_DIR="$PWD/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor"
export VLLM_CACHE_ROOT="$PWD/cache/vllm"
export XDG_CACHE_HOME="$PWD/cache/xdg"

# The launcher's venv: python, not `uv run`, so the launcher's inline dependency list is not used
source "$ROOT/venv/bin/activate"

# Ports from the job's first physical GPU: jobs sharing a node never share a GPU, so their vLLM, Harbor servers and
# capture proxies never collide. 50 apart per GPU covers 3 runs at +10 each plus the capture helper at +1.
PORT_OFFSET=$((50 * ${SLURM_JOB_GPUS%%,*}))
VLLM_PORT=$((18000 + PORT_OFFSET))
SERVER_PORT=$((19000 + PORT_OFFSET))
CAPTURE_PORT=$((20000 + PORT_OFFSET))
