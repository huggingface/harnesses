#!/bin/bash
# Read only the pinned Space release and image registry. No live solver calls.
set -euo pipefail
umask 077
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export AM_LOCAL=/tmp/atlas-home UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
mkdir -p "$AM_LOCAL" vm/tmp
test "$(uname -m)" = x86_64
# Prepare public packages in independent directories while checking the release.
# Never start a guest or pull private layers for an already qualified assignment.
. cloud/guest.sh
stop_replay_setup() {
    local pid
    for pid in "${fetch:-}" "${images:-}"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
    done
}
trap stop_replay_setup EXIT
run_vm_fetch & fetch=$!
command -v uv >/dev/null || (
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
    python -m pip install --disable-pip-version-check --quiet uv
)
(
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
    uv venv /tmp/images -q
    uv pip install --python /tmp/images/bin/python -q 'openenv==1.0.0'
    echo "Replay OpenEnv ready after ${SECONDS}s"
) & images=$!
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; uv sync --frozen --no-install-project --no-progress -q )
echo "Replay runner ready after ${SECONDS}s"
.venv/bin/python -m cloud.replay fetch
if test -f /tmp/qualification/done; then echo 'Verified all previous receipts'; exit 0; fi
wait "$images"
unset images
/tmp/images/bin/python -u cloud/replay_images.py
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
wait "$fetch"
unset fetch
trap - EXIT
echo "Replay inputs and guest packages verified after ${SECONDS}s"
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
start_vm first vm/tmp
. vm/tmp/docker.env
python -m cloud.replay run
