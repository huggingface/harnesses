"""One coordinator. Six blind review slots, separate control and solver guests."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from threading import BoundedSemaphore, Lock, Thread
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import httpx

from atlas.checkpoint import backup
from atlas.evolution.audit import audit
from atlas.evolution.journal import hold
from atlas.evolution.plan import (
    BASE,
    BUNDLES,
    RECORDS,
    ROUNDS,
    SELECTION,
    freeze,
    run_ids,
    tasks,
    trial,
)
from atlas.evolution.runtime import check_receipt
from atlas.meter import rates, totals
from atlas.spec import BUDGET_USD, CELLS, HERE, digest, now, read, save
from cloud.campaign import freeze_checkpoint, report
from cloud.solver_pool import DEADLINE, SolverPool, expired
from cloud.live import snapshot
from cloud.suite_review import check_record, confirm


DRAIN_SECONDS = 22 * 60


class DrainDeadline(RuntimeError):
    """Stop before committing more work, leaving prior results intact."""


def dispatch_deadline():
    """Translate the outer job's start time once, before any round work."""
    start = os.getenv("ATLAS_JOB_STARTED_EPOCH")
    limit = os.getenv("ATLAS_JOB_TIMEOUT_SECONDS")
    if start is None and limit is None:
        return None
    if not start or not limit or not start.isdecimal() or not limit.isdecimal():
        raise ValueError("Both HF job start and timeout must be integer seconds")
    tick, wall = time.monotonic(), time.time()
    if not 0 < int(start) <= wall or int(limit) <= 0:
        raise ValueError("Invalid HF job clock")
    return tick + (int(start) + int(limit) - wall - DRAIN_SECONDS)


def qualified(path):
    item = read(path / "qualified.json")
    key = item["sha256"]
    assert re.fullmatch("[0-9a-f]{64}", key)
    record = read(Path("/out/calibration/gpu") / (key + ".json"))
    original, expected = check_record()
    assert digest(record) == key and record["source"] == os.environ["SOURCE_COMMIT"]
    assert record["baseline_sha256"] == digest(original)
    assert record["slots"] == 6 and record["reasoning_budget"] == 2048
    assert confirm(record) == expected == item["fixtures"]

    def inputs(doc):
        return {r["id"]: r["preliminary"]["request_sha256"] for r in doc["fixtures"]}

    assert inputs(record) == inputs(original)
    for i in range(6):
        for name in ("local.key", "port"):
            assert (path / f"slot-{i}" / name).samefile(path / name)
    save(BASE / "hardware" / (key + ".json"), record)
    return key


def build(eid, guest, slot):
    assert re.fullmatch(r"vm/tmp/control[0-9]+", guest)
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "VIRTUAL_ENV",
            "AM_LOCAL",
            "HOME",
            "HF_HUB_DISABLE_TELEMETRY",
            "HF_HUB_DISABLE_PROGRESS_BARS",
        )
        if k in os.environ
    }
    env["ATLAS_GPU_CALIBRATION"] = os.environ["ATLAS_GPU_CALIBRATION"]
    env["ATLAS_REVIEW_PATH"] = str(
        Path(os.environ["ATLAS_REVIEW_PATH"]) / f"slot-{slot}"
    )
    started = now()
    task = subprocess.run(
        [
            "bash",
            "-ec",
            'source "$1"; shift; exec "$@"',
            "admission",
            guest + "/docker.env",
            sys.executable,
            "-u",
            "-m",
            "atlas.evolution.build",
            eid,
        ],
        check=False,
        env=env,
        cwd=HERE,
    )
    return dict(
        task=eid,
        started=started,
        finished=now(),
        slot=slot,
        guest=guest,
        code=task.returncode,
    )


def risk(n):
    live = rates()
    # Check the price envelope for one entire round at the maximum request size.
    # This is a forecast. The SQLite transaction remains the only reservation.
    limits = {}
    for cell, (_, model) in CELLS.items():
        entry = live[model]
        price = entry["pricing"]
        limits[cell] = (
            48
            * (price["input"] * entry["context_length"] + 32768 * price["output"])
            / 1e6
        )
    bounds = {}
    for eid in tasks(n):
        for rid in run_ids(eid):
            row = trial(rid)
            if row["status"] == "done":
                continue
            bounds[rid] = limits[row["cell"]]
    forecast = sum(bounds.values()) + (ROUNDS - n) * 6 * sum(limits.values())
    m = totals()
    free = BUDGET_USD - 50 - hold() - m["spent_usd"] - m["reserved_usd"]
    print(
        now(),
        "Budget",
        round(free, 4),
        "available, one round upper bound",
        round(sum(bounds.values()), 4),
        "USD, all remaining trials at full limits",
        round(forecast, 4),
        "USD",
        flush=True,
    )
    if bounds and max(bounds.values()) > free:
        raise RuntimeError("Not enough available for one worst case trial")
    return dict(
        remaining_usd=free,
        round_upper_bound_usd=sum(bounds.values()),
        remaining_trials_upper_bound_usd=forecast,
        # At most one active attempt per pending cell. If every unfinished
        # trial fits at full price, pricing all 36 as the most expensive cell
        # needlessly idles guests. Per-request ledger reservations still apply.
        capacity=(
            36 if sum(bounds.values()) <= free
            else min(36, int(free // max(limits.values())))
        ),
        price_sha256=digest(live),
    )


def active(client, port):
    try:
        body = client.get(f"http://127.0.0.1:{port}/metrics").raise_for_status().text
        m = re.search(r"^llamacpp:requests_processing\s+([\d.]+)", body, re.M)
        return int(float(m[1])) if m else None
    except httpx.HTTPError:
        return None


def store_rejections(eid):
    # Expose an early read-only diagnosis while other independent tasks finish.
    for p in (BASE / "rejections" / eid).glob("*.json"):
        row = read(p)
        assert row["id"] == eid and not row["gate"]["all_controls_passed"]
        dest = Path("/out/progress/issues") / eid / p.name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(p.read_bytes())
        assert read(dest) == row


def observe(n, stats, reviewers, peak, started, blocked):
    # The monitor only reads the solver ledger. A slow volume or an unavailable
    # estimate cannot prevent a solver from starting or invalidate a grade.
    try:
        sample = snapshot(
            n,
            stats,
            reviewers=reviewers,
            peak_reviewers=peak,
            started=started,
            blocked=blocked,
        )
        save(Path("/out/progress/speed.json"), sample)
    except Exception as error:
        print(now(), "Timing sample unavailable", type(error).__name__, flush=True)


_observing = Lock()


def observe_async(*args):
    """One best-effort sample across all rounds, outside the sealing path."""
    monitor, guard = observe, _observing
    if not guard.acquire(blocking=False):
        return

    def send():
        try:
            monitor(*args)
        finally:
            guard.release()

    try:
        Thread(target=send, daemon=True, name="atlas-telemetry").start()
    except RuntimeError:
        guard.release()
        print(now(), "Timing monitor unavailable", flush=True)


def run_level(n, calibration):
    until = dispatch_deadline()
    if expired(until):
        raise DrainDeadline("No time for a fresh round")
    freeze(n - 1)
    ids = tasks(n)
    assert len(set(ids)) == 6
    solvers = os.environ["ATLAS_SOLVER_GUESTS"].split()
    controls = os.environ["ATLAS_CONTROL_GUESTS"].split()
    assert controls and solvers and not set(controls).intersection(solvers)
    port = int((Path(os.environ["ATLAS_REVIEW_PATH"]) / "port").read_text())
    details = dict(
        round=n,
        started=now(),
        source=os.environ["SOURCE_COMMIT"],
        calibration=calibration,
        risks=risk(n),
        solver_guests=len(solvers),
        control_guests=len(controls),
        admissions=[],
        samples=[],
    )
    if until is not None:
        details["job_clock"] = dict(
            started_epoch=int(os.environ["ATLAS_JOB_STARTED_EPOCH"]),
            timeout_seconds=int(os.environ["ATLAS_JOB_TIMEOUT_SECONDS"]),
            drain_seconds=DRAIN_SECONDS,
        )
    blocked = {}
    slots = {g: BoundedSemaphore(2) for g in controls}

    def dispatch(eid, g, i):
        with slots[g]:
            if expired(until):
                return None
            return build(eid, g, i)

    with (
        SolverPool(
            n,
            solvers,
            price_sha256=details["risks"]["price_sha256"],
            dispatch_until=until,
            max_workers=min(
                int(os.environ.get("ATLAS_MAX_WORKERS", "36")),
                details["risks"].get("capacity", 36),
            ),
        ) as pool,
        ThreadPoolExecutor(max_workers=6) as executor,
        httpx.Client(
            timeout=1,
            trust_env=False,
            headers={
                "Authorization": "Bearer "
                + (Path(os.environ["ATLAS_REVIEW_PATH"]) / "local.key")
                .read_text()
                .strip()
            },
        ) as client,
    ):
        for eid in ids:
            if (RECORDS / (eid + ".json")).is_file():
                check_receipt(BUNDLES / eid, read(RECORDS / (eid + ".json")))
                try:
                    pool.admit(eid)
                except Exception as exc:
                    blocked[eid] = type(exc).__name__
                    print(now(), "Dispatch issue", eid, type(exc).__name__, flush=True)
        builds = {
            executor.submit(dispatch, eid, controls[i % len(controls)], i): eid
            for i, eid in enumerate(ids)
            if not (RECORDS / (eid + ".json")).is_file()
        }
        print(now(), "Concurrent admissions", n, list(builds.values()), flush=True)
        last = sampled = 0
        draining = False
        peak = 0
        while True:
            if builds:
                ready, _ = wait(builds, timeout=2, return_when=FIRST_COMPLETED)
                eligible = []
                for future in ready:
                    eid = builds.pop(future)
                    try:
                        result = future.result()
                        if result is None:
                            blocked[eid] = DEADLINE
                            continue
                        details["admissions"].append(result)
                        if result["code"]:
                            blocked[eid] = "admission"
                            store_rejections(eid)
                            print(now(), "Check required", eid, flush=True)
                            continue
                        check_receipt(BUNDLES / eid, read(RECORDS / (eid + ".json")))
                        eligible.append(eid)
                    except Exception as error:
                        blocked[eid] = type(error).__name__
                        print(
                            now(),
                            "Admission issue",
                            eid,
                            type(error).__name__,
                            flush=True,
                        )
                if ready:
                    # No solver may start until its complete gate is recoverable.
                    backup()
                    for eid in eligible:
                        try:
                            pool.admit(eid)
                        except Exception as exc:
                            blocked[eid] = type(exc).__name__
                            print(
                                now(),
                                "Dispatch issue",
                                eid,
                                type(exc).__name__,
                                flush=True,
                            )
            count = active(client, port) if builds else 0
            stats = pool.stats()
            current = time.monotonic()
            if current - last >= 15 or (count or 0) > peak:
                peak = max(count or 0, peak)
                sample = dict(at=now(), reviewers=count, solvers=stats)
                details["samples"].append(sample)
                print(
                    now(),
                    "Activity",
                    n,
                    "reviewers",
                    count,
                    "solver pool",
                    json.dumps(stats),
                    flush=True,
                )
                last = current
            if current - sampled >= 30:
                observe_async(n, stats, count, peak, details["started"], dict(blocked))
                sampled = current
            if not draining and expired(until):
                draining = True
                print(now(), "Job dispatch closed, draining active work", flush=True)
                # Retain a recoverable snapshot even if a running subprocess
                # or reviewer never returns before HF terminates the job.
                if builds or stats.get("active"):
                    backup()
            if not builds:
                remaining = next(
                    (eid for eid in ids if eid not in blocked and not pool.ready(eid)),
                    None,
                )
                if remaining is None:
                    break
                pool.wait(remaining, timeout=3)
        blocked.update(pool.drain())
        observe_async(n, pool.stats(), 0, peak, details["started"], dict(blocked))
        details.update(
            peak_reviewers=peak, solvers=pool.stats(), blocked=blocked, finished=now()
        )
    save(BASE / "performance" / (digest(details) + ".json"), details)
    print(now(), "Round drain", n, details["solvers"], "blocked", blocked, flush=True)
    if blocked and set(blocked.values()) == {DEADLINE}:
        raise DrainDeadline(f"Deferred {len(blocked)} assignments")
    if blocked:
        raise RuntimeError(
            "Review or recovery required before selection: " + str(blocked)
        )
    # Recheck the archived sessions and all controls before selecting a parent.
    audited = audit()
    assert audited["trials"] == 36 * n and audited["controls"] == 30 * n
    selected = freeze(n)
    print(
        now(),
        "Round complete",
        n,
        "solved",
        sum(t["passed"] for t in selected["scores"]),
        "/36",
        selected["selected"],
        flush=True,
    )


def seal(done=False):
    backup()
    freeze_checkpoint()
    return report(done)


def main():
    key = qualified(Path(os.environ["ATLAS_REVIEW_PATH"]))
    os.environ["ATLAS_GPU_CALIBRATION"] = key
    print("GPU review binding", key, flush=True)
    for n in range(1, ROUNDS + 1):
        if (SELECTION / f"round-{n}.json").exists():
            freeze(n)
            continue
        try:
            run_level(n, key)
        except DrainDeadline as exc:
            seal()
            print(
                now(), "Saved partial campaign at job deadline", n, str(exc), flush=True
            )
            return
        except Exception:
            seal()
            raise
        info = seal()
        assert info["audit"]["rounds"] == n
    # The independent exporter repeats the scan against the same immutable snapshot.
    report(True)


if __name__ == "__main__":
    main()
