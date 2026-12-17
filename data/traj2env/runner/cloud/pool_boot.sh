#!/bin/bash
# Source once in the authoritative controller after selecting the state prefix.
set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1
. cloud/setup.sh
( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; python -m cloud.guest_pool boot )
. vm/tmp/pool.env
python -m atlas.checkpoint
python -m atlas.restore
echo 'Cloud runtime ready'
