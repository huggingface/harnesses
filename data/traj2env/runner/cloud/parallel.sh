#!/bin/bash
# Keep one coordinator, SQLite ledger and read-only review model across barriers.
set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
. cloud/setup.sh
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; python -m cloud.guest_pool boot ) & guests=$!
export PATH="$PATH:/usr/local/nvidia/bin:/usr/local/cuda/bin"
(
 unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
 python - <<'PY_CHECK'
from cloud.calibration import check_record
from cloud.suite_review import check_record as suite
from cloud.telemetry_probes import check_record as probes
check_record()
probes()
print("Whole-suite reviewer verified",suite()[1])
PY_CHECK
)
. cloud/gpu_reviewer.sh
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; python -m cloud.gpu_context ) & sizing=$!
wait "$guests"
. vm/tmp/pool.env
# Every review reads the entire evidence. This independent sizing audit makes
# no model requests and never controls a selection.
wait "$sizing" || echo 'Early context check unavailable. Full evidence and review remain mandatory.'
if [[ -n "${ATLAS_WAIT_FOR:-}" ]]; then
 INPUT_SHA256=$(python -m cloud.warm_start handoff)
 export INPUT_SHA256
 test "$RUN_ROOT" = /out/state
 ln -s "$RUN_ROOT" /data/workspaces/atlas-matrix
 python -m cloud.restore
fi
python -m atlas.restore
echo "Verified warm GPU and Docker guests"
python -u -m cloud.parallel_campaign
