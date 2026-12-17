# Running Atlas evolution on Hugging Face

The [private results table](https://huggingface.co/spaces/burtenshaw/agent-artifacts/blob/main/atlas/evolution/results.md) contains links to each scored session and each reusable task. The [private Space](https://huggingface.co/spaces/burtenshaw/agent-artifacts) opens the original dashboard. Choose **Evolution** to see the new rounds. The Files tab also serves the [offline package](https://huggingface.co/spaces/burtenshaw/agent-artifacts/resolve/main/atlas/evolution/evidence.zip). Extract it and open `evolution.html` to follow the evidence links without a running Space.

## Execution

The controller, blind reviewer, solver clients, Docker guests, OpenEnv image builder and publisher all run on Hugging Face Jobs. Round two used a CPU reviewer. Rounds three through six used H200 hosts verified against six calibration cases. The job starts from a SHA-256 digest in [private HF Containers](https://huggingface.co/containers/burtenshaw/traj2env-atlas). HF Jobs mounts a [private bucket](https://huggingface.co/buckets/burtenshaw/traj2env-atlas) at `/out`. No local Docker daemon or model installation is required.

The original checkpoint is `01b343d963994aa6163b870c523ec9a6274243bdcc2f47ed2ae98d03ff1809b9`. Its source bundle came from revision `3f268e524142fedad85afcf00739c71c03888bba`. The current branch adds recovery, per-task metering, the six-round selection procedure and the independent release job. The original source and all recovered grades stay separate from the new runtime files.

The bucket prefix is `experiments/atlas-ts-20261216`. These paths are relative to that prefix.

| Path | Purpose |
| --- | --- |
| `initial/` | Unmodified handoff, with the original 17 completed grades and provider receipts |
| `source/` | Source archives by Git revision. A job verifies the compressed archive checksum before extraction |
| `base/` | Original offline Python image archive |
| `images-v2/` and `rebuild/` | OpenEnv build receipts and independently reproduced image pins |
| `state/latest.json` | Index and SHA-256 of the current alternating checkpoint |
| `state/evolution/` | Initial provider journal, per-task request logs and individual completed sessions |
| `state/evolution/pool/` | Per-attempt assignment and completion records for parallel solvers |
| `compute/` | Timestamped Jobs accounting snapshots keyed by SHA-256 |
| `progress/latest.json` | Audited, aggregate progress as of the most recent batch |
| `frozen/<sha256>/` | Read-only input for publishing a round while the next round runs |
| `portable/` | Build receipts and starter image pins checked against the public workspace |
| `qualified/` | Per-image replay receipts keyed by the exported archive, image digest, controls, submitted files and grades |
| `calibration/` | Reviewer challenges and constant-response checks |
| `publications/` | SHA-256 of each managed Space file by publication revision |

## Grading and recovery

The shared provider meter reserves a worst-case request before inference. The provider reports usage through the same broker. Missing usage stays reserved. The conservative hold for the unarchived batch and the combined CPU and GPU allowance reduce the available balance. Compute charges are tracked separately in the Jobs snapshot. Each release includes the snapshot taken before its export job started.

A solver sees a project tool, the editable starter and public test feedback. Each submission runs in a separate offline Docker container. The hidden verifier receives the submitted workspace in a clean container. The controller checks the image digest, replays writes, compares the recorded workspace checksum, scans the normalized trace and checks the ledger. OpenEnv 1.0.0 runs in its own build environment. The original evaluation stack retains its locked OpenEnv Core, Harbor, Tasksmith and Repo2RLEnv versions.

Only one job owns the active campaign. After an interruption, inspect its final state before reusing the writable prefix. The next controller checks `INPUT_SHA256` against the stored index, reconstructs the ledger and restores individually archived results. A graded zero remains a completed trial. A failed infrastructure attempt can be retried after resolving the underlying failure. Its usage and any reservation remain attached to its trial ID. Review failures retain their original evidence and must pass Tasksmith before solver admission.

The parallel launcher `cloud/parallel.sh` starts six independent review slots. Its H200 server stays loaded across round boundaries. Solver workers use a separate guest pool and immutable assignments. The controller admits each variant immediately after its review and five controls pass. The pool adjusts a ceiling of 36 sessions according to the provider response and guest health.

A frozen selection requires all 36 grades in the round. The report presents round five separately because round six is the fifth repeat after the initial evolution.

## Recheck a frozen release

The following example runs the evidence and image checks on HF Jobs using a specific source archive, frozen checkpoint and current Space parent. Use the values recorded in the associated receipt. The compute snapshot accompanies the previous release, so a recheck can reproduce its accounting date. The `check` mode leaves the Space unchanged. It can populate missing private image pins or receipts. The CLI supplies the signed-in Hub credential through the Jobs secret channel.

```bash
export PREFIX=hf://buckets/burtenshaw/traj2env-atlas/experiments/atlas-ts-20261216
export IMAGE=cr.hf.co/burtenshaw/traj2env-atlas@sha256:e45babc0f4a3cbebfb5aa09752b07806310b8433f346a312f7ed9818d5bb1307
hf jobs run --flavor cpu-upgrade --timeout 50m --attempts 1 --detach \
  --secrets HF_TOKEN --volume "$PREFIX:/out:rw" \
  --env SOURCE_COMMIT="$REV" --env ARCHIVE_SHA256="$ARCHIVE_SHA256" \
  --env INPUT_SHA256="$STATE_SHA256" --env SNAPSHOT_DIR="frozen/$STATE_SHA256" \
  --env COMPUTE_SHA256="$COMPUTE_SHA256" \
  --env SPACE_PARENT="$SPACE_PARENT" --env PUBLISH_MODE=check --env TEST_DASHBOARD=1 \
  -- "$IMAGE" bash -ec '
    set -euo pipefail
    umask 077
    mkdir /tmp/run
    cd /tmp/run
    cp "/out/source/runner-$SOURCE_COMMIT.tar.gz" /tmp/source.tgz
    echo "$ARCHIVE_SHA256  /tmp/source.tgz" | sha256sum -c -
    tar xzf /tmp/source.tgz
    bash cloud/release.sh'
```

The Space publisher checks the account, private visibility and parent revision before writing. It verifies all changed file hashes against the Hub tree and downloads the main outputs again at the new revision. The original `atlas.html` must match its original SHA-256 before and after the write.

To check an exported round independently, use the same source archive, private mount, HF registry image and secret channel. Set `RELEASE_SHA` to a verified Space commit and `CHECK_ROUND` to the round number. Run `bash cloud/replay.sh` after extraction. The script fetches the published archive by revision, compares its hash to the publication receipt, and verifies the registry layers before starting the offline guest. Previously matched tasks with the same evidence are skipped. The portable check reads no live solver state and makes no inference requests. The next release includes each verified receipt in `image-replays.json`.

For one worker per image, set `CHECK_EID` to the assigned task and `CHECK_TASKS` to the number of tasks published for the round before filtering. The first five round-six images came from a 210-grade publication with `CHECK_TASKS=5`. The last came from the 216-grade publication with `CHECK_TASKS=6`. The final export sets `REQUIRE_FULL_REPLAY=1` to require all 36 receipts. An independent HF Job then runs `python -m cloud.verify_release` against the final `RELEASE_SHA` with the bucket mounted read-only and the same locked environments as the exporter.

For image recovery, the optional `rebuild.py` runs on the pinned Python base with OpenEnv 1.0.0, the private bucket mounted at `/out` and the saved image directory mounted at `/original`. It validates the grading archive and the complete dependency lock, runs `openenv harbor build-images` and verifies both digests. The `portable.py` export adds only the starter to the original Python base. It checks every appended file and every base layer. Never mount controls, reference repairs or the full report into a solver job.
