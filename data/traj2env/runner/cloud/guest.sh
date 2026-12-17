#!/bin/bash
# Shared, offline guest startup for both the solver and the image replay jobs.
run_vm_fetch() {
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
    sed -i -e 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources
    apt-get -o Acquire::Retries=3 update -qq
    cd vm/tmp
    python -u ../fetch.py > /tmp/atlas-fetch.log 2>&1 || { tail -14 /tmp/atlas-fetch.log; exit 1; }
    echo "Linux guest packages verified"
}

start_vm() {
  local name="$1" dir="$2"
  local result=/tmp/atlas-launch-"$name".log
  ( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; exec bash vm/launch.sh "$name" ) >"$result" 2>&1 &
  local pid=$!
  echo "Booting $name"
  for step in {1..160}; do
    if ((step%15==0)); then echo "$name startup $step"; tail -3 "$result" | cut -c1-160; if test -f "$dir/vm.log"; then tail -3 "$dir/vm.log" | cut -c1-160;fi;fi
    if ! kill -0 "$pid" 2>/dev/null; then tail -16 "$result"; exit 11; fi
    if [ -f "$dir/docker.env" ] && (source "$dir/docker.env"; timeout 5 docker version --format '{{.Server.Version}}' >/dev/null 2>&1); then
        ( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
          source "$dir/docker.env"
          echo "Loading grading image $name"; timeout 270 docker image load -i /tmp/grade.tar
          python -c "from atlas.evolution.runtime import assert_image;assert_image()"
          echo "Verified $name offline Docker runtime"
        )
        return
    fi
    sleep 2
  done
  tail -12 "$result"
  tail -12 "$dir/vm.log"
  exit 12
}
