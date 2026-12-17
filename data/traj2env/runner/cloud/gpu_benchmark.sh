#!/bin/bash
# Standalone HF Job. Only content-addressed calibration evidence goes to /out.
set -euo pipefail
umask 077
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export AM_LOCAL=/tmp/atlas-gpu-qualify UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
command -v uv >/dev/null || python -m pip install --disable-pip-version-check --quiet uv
uv sync --frozen --no-install-project --no-progress -q
export PATH="$PWD/.venv/bin:$PATH"
. cloud/gpu_reviewer.sh
