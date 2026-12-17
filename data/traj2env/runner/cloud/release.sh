#!/bin/bash
# Read a sealed snapshot. No access to either Docker socket or provider requests.
set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1 UV_NO_PROGRESS=1
command -v uv >/dev/null || python -m pip install --disable-pip-version-check --quiet uv
if [[ "${TEST_DASHBOARD:-0}" == 1 ]]; then
 ( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
   export DEBIAN_FRONTEND=noninteractive
   sed -i -e 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources
   apt-get -o Acquire::Retries=3 update -qq
   apt-get -o Acquire::Retries=3 install -y --no-install-recommends chromium >/tmp/browser.log 2>&1 || { tail -5 /tmp/browser.log; exit 1; }
   uv venv /tmp/browser -q
   uv pip install --python /tmp/browser/bin/python -q 'playwright==1.57.0'
   chromium --version
 ) & qa=$!
fi
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; uv venv /tmp/images -q; uv pip install --python /tmp/images/bin/python -q 'openenv==1.0.0' ) & images=$!
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; uv sync --frozen --no-install-project -q; export PATH="$PWD/.venv/bin:$PATH"; python -m pytest -q cloud/test_parallel_checks.py cloud/test_speed_chart.py cloud/test_verify_release.py cloud/test_limit_analysis.py cloud/test_performance.py cloud/test_analysis.py cloud/test_summary.py cloud/test_judge_check.py cloud/test_review_scope.py; python -m cloud.snapshot )
wait "$images"
PATH="/tmp/images/bin:$PATH" /tmp/images/bin/python -u cloud/portable.py
if [[ "${PUBLISH_MODE:-images}" != images ]]; then
 if [[ "${TEST_DASHBOARD:-0}" == 1 ]]; then wait "$qa"; fi
 PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m cloud.release
fi
