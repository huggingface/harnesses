#!/bin/bash
set -euo pipefail
umask 077
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export AM_LOCAL=/tmp/atlas-home UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$AM_LOCAL" /tmp/atlas-run vm/tmp /data/workspaces
test -n "$RUN_ROOT"
if [[ -z "${ATLAS_WAIT_FOR:-}" ]]; then
 mkdir -p "$RUN_ROOT"
 ln -s "$RUN_ROOT" /data/workspaces/atlas-matrix
fi
test "$(uname -m)" = x86_64
command -v uv >/dev/null || python -m pip install --disable-pip-version-check --quiet uv
(unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; python -I /opt/install_clients.py)
ln -sf /opt/pi-coding-agent/dist/bundle/cli.js /usr/local/bin/pi
export OPENCODE_DISABLE_MODELS_FETCH=1 PI_OFFLINE=1
test "$(pi --version)" = 1.10.0
test "$(opencode --version)" = 1.19.6
echo "Pi $(pi --version) and OpenCode $(opencode --version)"
unset OPENCODE_DISABLE_MODELS_FETCH PI_OFFLINE
. cloud/guest.sh
run_vm_fetch & fetch=$!
(uv venv /tmp/images -q && uv pip install --python /tmp/images/bin/python -q 'openenv==1.0.0' && /tmp/images/bin/python -u cloud/pull_image.py) & image=$!
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; uv sync --frozen --no-install-project --no-progress -q ) & sync=$!
wait "$sync"
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
echo "Runner dependencies installed"
if [[ -n "${ATLAS_WAIT_FOR:-}" ]]; then
 (unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; python -m cloud.warm_start frozen)
else
 python -m cloud.restore
fi
(unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; python -m pytest -q tests/test_harness.py tests/test_budget.py cloud/test_campaign.py --basetemp=/tmp/fake) > /tmp/harness.log 2>&1 || { grep -E '^FAILED|^ERROR|[0-9]+ (failed|passed)' /tmp/harness.log |tail -14; find /tmp/fake -name harness.stderr -exec tail -c 700 {} \; ; exit 1; }
tail -1 /tmp/harness.log
wait "$fetch"; wait "$image"
test -s /tmp/grade.tar
export PERSIST=/data/workspaces/atlas-matrix
