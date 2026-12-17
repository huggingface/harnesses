#!/bin/bash
# This job writes only the image cache. Publishing requires a separate complete audit.
set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 UV_NO_PROGRESS=1
command -v uv >/dev/null || python -m pip install --disable-pip-version-check --quiet uv
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; uv venv /tmp/images -q; uv pip install --python /tmp/images/bin/python -q 'openenv==1.0.0' ) & images=$!
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; uv sync --frozen --no-install-project -q; .venv/bin/python -m cloud.stage_images )
wait "$images"
PATH="/tmp/images/bin:$PATH" /tmp/images/bin/python -u cloud/portable.py
