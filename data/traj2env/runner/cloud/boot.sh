#!/bin/bash
set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1
. cloud/setup.sh
start_vm first vm/tmp & first=$!
start_vm second vm/tmp/second & second=$!
if [[ "${ATLAS_SHARDS:-1}" == 3 ]]; then
  start_vm third vm/tmp/third & third=$!
  start_vm fourth vm/tmp/fourth & fourth=$!
  wait "$third"; wait "$fourth"
fi
wait "$first"
wait "$second"
(
 unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
 source vm/tmp/docker.env
 python -u - <<'PY'
from atlas.evolution.runtime import verify,BUNDLES,ChildExecution
from atlas.spec import ROOT
t=BUNDLES/'queue--ts-a'
for k,f in [('noop',None),('oracle',t/'solution/solve.sh')]:
    d=verify(t,script=f)
    print(k,d['reward'],d['passed_tests'],d['total_tests'])
    assert d['reward']==int(k=='oracle')
e=ChildExecution(t.name, ROOT/'smoke')
assert e.check(e.starter.files)[0]==1
print("Public checks, isolated no-op and oracle verified")
PY
)
if [[ "${ATLAS_SHARDS:-1}" == 3 ]]; then
 for guest in third fourth; do
   if ! (
     unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
     source "vm/tmp/$guest/docker.env" || exit 1
     python -u - "$guest" <<'PY_GUEST'
import sys
from atlas.evolution.runtime import ChildExecution
from atlas.spec import ROOT
guest = sys.argv[1]
case = ChildExecution("queue--ts-a", ROOT/("smoke-"+guest))
assert case.check(case.starter.files)[0]==1
print("Verified pre-solver check on",guest)
PY_GUEST
   ); then
     echo "Using the verified first solver guest after preflight failed on $guest"
     export ATLAS_SHARDS=1 ATLAS_WORKERS=2
     break
   fi
 done
fi
python -m atlas.checkpoint
python -m atlas.restore
echo 'Cloud runtime ready'
