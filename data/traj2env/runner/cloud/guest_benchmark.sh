#!/bin/bash
# Needs only the frozen checkpoint on a read-only bucket and the private HF image.
set -euo pipefail
umask 077
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export AM_LOCAL=/tmp/guest-home UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
mkdir -p "$AM_LOCAL" vm/tmp
test "$(uname -m)" = x86_64
command -v uv >/dev/null || python -m pip install --disable-pip-version-check --quiet uv
. cloud/guest.sh
run_vm_fetch & fetch=$!
(uv venv /tmp/images -q && uv pip install --python /tmp/images/bin/python -q 'openenv==1.0.0' && /tmp/images/bin/python -u cloud/pull_image.py) & image=$!
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
uv sync --frozen --no-install-project --no-progress -q
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
python - <<'RESTORE'
from pathlib import Path
import os, re
from atlas.spec import ROOT,read
from atlas.restore import extract_checked
key=os.environ["INPUT_SHA256"]
assert re.fullmatch("[0-9a-f]{64}",key)
path=Path("/out/frozen") / key
assert read(path/"latest.json")["sha256"]==key
extract_checked(path,ROOT)
RESTORE
wait "$fetch"; wait "$image"
python -m cloud.guest_pool boot
. vm/tmp/pool.env
python -m cloud.guest_pool stress
