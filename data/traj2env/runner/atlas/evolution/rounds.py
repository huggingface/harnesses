"""Run a finite set of requested Tasksmith rounds. Stop before branching on a gap."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..checkpoint import backup
from ..spec import CELLS, HERE, now
from .plan import RECORDS, ROUNDS, TRIALS, freeze, run_ids, tasks, trial


def child_process(eid, *, build, workers=3, retry=False, shard=None):
    if (
        not build
        and shard is None
        and workers == 6
        and os.getenv("ATLAS_SHARDS") == "3"
    ):
        # Each pair has a separate Docker guest and scratch directory. All three
        # processes still reserve against a single SQLite ledger and lock.
        groups = [tuple(CELLS)[i::3] for i in range(3)]
        assert all(len(group) == 2 for group in groups)
        assert sorted(c for group in groups for c in group) == sorted(CELLS)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [
                pool.submit(
                    child_process,
                    eid,
                    build=False,
                    workers=2,
                    retry=retry,
                    shard=(vm, group),
                )
                for vm, group in zip(
                    ("vm/tmp", "vm/tmp/third", "vm/tmp/fourth"), groups, strict=True
                )
            ]
            return int(any([job.result() for job in jobs]))

    # The control process has no model or user credentials. The evaluation process
    # removes the scoped Hub token from its environment before running an agent.
    vm = Path("vm/tmp/second" if build else "vm/tmp")
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "PATH",
            "VIRTUAL_ENV",
            "UV_PROJECT_ENVIRONMENT",
            "AM_LOCAL",
            "LANG",
            "LC_ALL",
            "HOME",
            "HF_HUB_DISABLE_TELEMETRY",
            "HF_HUB_DISABLE_PROGRESS_BARS",
            "PYTHONPYCACHEPREFIX",
            "ATLAS_REVIEW_PATH",
            "UV_CACHE_DIR",
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
        }
    }
    flags = []
    if not build:
        env.update(
            {
                k: os.environ[k]
                for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
                if k in os.environ
            }
        )
        flags = ["--workers", str(workers)]
        if shard:
            vm = Path(shard[0])
            flags += ["--only", *shard[1]]
        if retry:
            flags.append("--retry")
    command = [
        "bash",
        "-ec",
        'source "$1";shift; exec "$@"',
        "atlas",
        str(vm / "docker.env"),
        sys.executable,
        "-u",
        "-m",
        "atlas.evolution.build" if build else "atlas.evolution.evaluate",
        eid,
        *flags,
    ]
    print(now(), "Starting", eid, "checks" if build else "evaluation", flush=True)
    return subprocess.run(command, cwd=HERE, env=env, check=False).returncode


def startup_timeouts(rows):
    """Select only first-attempt guest failures before a solver ever ran."""
    allowed = []
    for row in rows:
        if not (
            row["status"] == "failed"
            and row.get("reason") == "TimeoutExpired"
            and row.get("attempt") == 1
            and row.get("reward") is None
            and all(
                row.get(k) == 0
                for k in (
                    "requests",
                    "cost_usd",
                    "reserved_usd",
                    "prompt_tokens",
                    "completion_tokens",
                )
            )
        ):
            continue
        folder = TRIALS / row["id"]
        if any(
            (folder / name).exists()
            for name in (
                "checks.json",
                "harness.json",
                "trajectory.json",
                "active-trajectory.json",
                "verifier.json",
                "incomplete.json",
            )
        ):
            continue
        allowed.append(row["cell"])
    return allowed


def recover_startup(eid):
    rows = [trial(r) for r in run_ids(eid)]
    cells = startup_timeouts(rows)
    if not cells:
        return None
    print(
        now(),
        "One retry on the preflight guest before any provider request",
        eid,
        cells,
        flush=True,
    )
    return child_process(
        eid, build=False, workers=1, retry=True, shard=("vm/tmp", cells)
    )


def run(n, workers=3, on_batch=None):
    if n > 1:
        freeze(n - 1)
    else:
        freeze(0)
    ids = tasks(n)
    order = ids[::2] + ids[1::2]
    failed = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        builds = {pool.submit(child_process, eid, build=True): eid for eid in order}
        for future in as_completed(builds):
            eid = builds[future]
            if future.result():
                print(now(), "Check required", eid, flush=True)
                failed.append(eid)
                continue
            assert (RECORDS / (eid + ".json")).exists()
            if all(trial(r)["status"] == "done" for r in run_ids(eid)):
                continue
            backup()
            rc = recover_startup(eid)
            if rc is None or (
                not rc and any(trial(r)["status"] == "pending" for r in run_ids(eid))
            ):
                rc = child_process(eid, build=False, workers=workers)
                if rc:
                    recovered = recover_startup(eid)
                    if recovered is not None:
                        rc = recovered
            if not rc:
                rc = int(any(trial(r)["status"] != "done" for r in run_ids(eid)))
            backup()
            if rc:
                pending = [
                    trial(r) for r in run_ids(eid) if trial(r)["status"] != "done"
                ]
                temporary = {
                    "RemoteProtocolError",
                    "ReadTimeout",
                    "ConnectTimeout",
                    "ConnectError",
                    "WriteTimeout",
                    "stream_error",
                    "ReadError",
                    "provider_http_429",
                    "provider_http_500",
                    "provider_http_502",
                    "provider_http_503",
                    "provider_http_504",
                }
                if pending and all(
                    x["status"] == "failed"
                    and x["attempt"] == 1
                    and x.get("reason")
                    and set(x["reason"].split(",")) <= temporary
                    for x in pending
                ):
                    print(
                        now(),
                        "One retry for ungraded infrastructure errors",
                        [x["id"] for x in pending],
                        flush=True,
                    )
                    rc = child_process(eid, build=False, workers=2, retry=True)
            if on_batch:
                on_batch()
            if rc:
                for other in builds:
                    other.cancel()
                raise RuntimeError(
                    f"Evaluation paused on {eid}, inspect the saved records"
                )
    backup()
    if failed:
        raise RuntimeError(
            f"Review the following tasks before selecting new parents: {failed}"
        )
    result = freeze(n)
    print(
        now(),
        "Round complete",
        n,
        "solved",
        sum(x["passed"] for x in result["scores"]),
        "/36",
        result["selected"],
        flush=True,
    )
    backup()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("first", type=int, choices=range(1, ROUNDS + 1))
    p.add_argument("--through", type=int, choices=range(1, ROUNDS + 1))
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    a = p.parse_args()
    if a.through and a.through < a.first:
        raise ValueError("Invalid round range")
    for n in range(a.first, (a.through or a.first) + 1):
        run(n, a.workers)


if __name__ == "__main__":
    main()
