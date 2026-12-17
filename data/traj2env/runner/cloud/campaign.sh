#!/bin/bash
# Single finite matrix. Model requests use only the shared per-trial meter.
set -eu -o pipefail
export PYTHONUNBUFFERED=1
. cloud/boot.sh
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
. cloud/reviewer.sh
python -u -m cloud.campaign
