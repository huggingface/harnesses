set -euo pipefail
. cloud/boot.sh
(
 unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
 python -m pytest -q tests/test_evo_*.py tests/test_replay.py > /tmp/atlas-fixtures.log 2>&1 || { tail -6 /tmp/atlas-fixtures.log; exit 1; }
 tail -2 /tmp/atlas-fixtures.log
 python -u -m atlas.evolution.audit --scan
)
(
 source vm/tmp/docker.env
 python -u -m atlas.evolution.evaluate queue--ts-b --retry --only opencode-qwen --workers 1
)
python -m atlas.evolution.audit
