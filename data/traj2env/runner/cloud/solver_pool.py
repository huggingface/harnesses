"""One round, one local spend ledger, preflighted Docker guests.

The coordinator admits a variant only after its task and controls are durable.
Every paid child uses the existing run_one, proxy, SQLite reservations, usage
journal and result archive. Workers never write full campaign checkpoints.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from functools import partial
from math import ceil
from statistics import median

from atlas.evolution.journal import DURABLE
from atlas.evolution.plan import BUNDLES, RECORDS, TRIALS, run_ids, tasks, trial
from atlas.evolution.rounds import startup_timeouts
from atlas.meter import DB, rates
from atlas.spec import HERE, ROOT, digest, now, read

THROTTLE_COOLDOWN_S = 6
DEADLINE = "dispatch_deadline"
TEMPORARY = {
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
FATAL = {
    "provider_http_401",
    "provider_http_402",
    "provider_http_403",
    "budget_limit",
    "credential_blocked",
}


def _attempt(row):
    """Admit only untouched records or a single known infrastructure retry."""
    folder = TRIALS / row["id"]
    if row.get("reward") is not None or any(
        (folder / name).exists() for name in ("verifier.json", "trajectory.json")
    ):
        return None
    if row["status"] == "pending":
        return 1
    if row["status"] == "failed" and row.get("attempt") == 1:
        if (
            startup_timeouts([row])
            or set((row.get("reason") or "").split(",")) <= TEMPORARY
        ):
            return 2
    return None


def _check(eid):
    from atlas.evolution.runtime import check_receipt

    check_receipt(BUNDLES / eid, read(RECORDS / (eid + ".json")))


def _worker(rid, attempt):
    from atlas.matrix import run_one, token_for_run
    from atlas.evolution.runtime import assert_image

    token = token_for_run()
    eid = rid.split("--by--")[0]
    assert_image()
    _check(eid)
    row = trial(rid)
    assignment = read(DURABLE / "pool" / rid / f"{attempt}-assigned.json")
    if (
        _attempt(row) != attempt
        or digest(assignment) != os.environ["ATLAS_SOLVER_CLAIM"]
        or assignment["previous"] != digest(row)
        or assignment["id"] != rid
        or assignment["attempt"] != attempt
    ):
        raise RuntimeError("Attempt changed before dispatch")
    prices = read(ROOT / "rates.json")
    if digest(prices) != assignment["price_sha256"]:
        raise RuntimeError("Price snapshot changed before dispatch")
    run_one(rid, token, prices, retry=(attempt == 2), evolved=True)


def _write(path, obj):
    """Never reuse an assignment, even after a crash before the first call."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(json.dumps(obj, allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    if read(path) != obj:
        raise OSError("Assignment receipt readback mismatch")


def expired(dispatch_until):
    return dispatch_until is not None and time.monotonic() >= dispatch_until


def _dispatch(rid, attempt, guest, price_sha256, *, dispatch_until=None):
    from cloud.guest_pool import healthy

    if expired(dispatch_until):
        return DEADLINE
    if not healthy(guest):
        return "unhealthy"
    row = trial(rid)
    if _attempt(row) != attempt or (DURABLE / "completed" / (rid + ".tar.gz")).exists():
        return "conflicting_record"
    if attempt == 1 or row.get("reason") == "TimeoutExpired":
        with _ledger(timeout=60) as con:
            if con.execute(
                "SELECT 1 FROM calls WHERE run=? LIMIT 1", (rid,)
            ).fetchone():
                return "prior_usage"
    assignment = dict(
        id=rid,
        attempt=attempt,
        guest=guest,
        time=now(),
        controller=os.getenv("SOURCE_COMMIT"),
        previous=digest(row),
        price_sha256=price_sha256,
    )
    directory = DURABLE / "pool" / rid
    # The durable claim commits this attempt. Finish every claimed trial
    # even if the cutoff passes while its receipt is being synchronized.
    if expired(dispatch_until):
        return DEADLINE
    _write(directory / f"{attempt}-assigned.json", assignment)
    keep = {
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
        "UV_CACHE_DIR",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    }
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    env["ATLAS_SOLVER_CLAIM"] = digest(assignment)
    command = [
        "bash",
        "-ec",
        'source "$1"; shift; exec "$@"',
        "atlas",
        guest + "/docker.env",
        sys.executable,
        "-u",
        "-m",
        "cloud.solver_pool",
        rid,
        str(attempt),
    ]
    rc = subprocess.run(command, cwd=HERE, env=env, check=False).returncode
    result = trial(rid)
    receipt = dict(
        assignment=digest(assignment),
        returncode=rc,
        time=now(),
        record=digest(result),
        status=result["status"],
    )
    _write(directory / f"{attempt}-finished.json", receipt)
    if rc or result.get("attempt") != attempt:
        return "worker_error"
    return "returned"


def _ledger(timeout=1.0):
    return closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True, timeout=timeout))


class Ramp:
    """Adjust future admissions only. Running episodes keep their full limits."""

    def __init__(self, maximum, when):
        self.steps = sorted({min(maximum, n) for n in (3, 6, 12, 18, 24, 36)})
        self.cap = min(maximum, 12)
        self.since = when
        self.clean = 0
        self.last_cut = float("-inf")

    def update(self, when, active, successes=0, pressure=None):
        index = self.steps.index(self.cap)
        if pressure:
            if when - self.last_cut >= 15:
                self.cap = self.steps[max(index - 1, 0)]
                self.last_cut = when
            self.since, self.clean = when, 0
        elif active >= self.cap:
            self.clean += successes
            if (
                index + 1 < len(self.steps)
                and self.clean >= max(3, self.cap // 2)
                and when - self.since >= 15
            ):
                self.cap = self.steps[index + 1]
                self.since, self.clean = when, 0
        return self.cap


class SolverPool:
    """Call admit(eid) for each successful build, then drain before selection."""

    def __init__(
        self,
        round_no,
        guests,
        *,
        slots_per_guest=3,
        max_workers=36,
        price_sha256=None,
        dispatch_until=None,
    ):
        self.price_sha256 = price_sha256
        self.dispatch_until = dispatch_until
        self.dispatch = (
            partial(_dispatch, dispatch_until=dispatch_until)
            if dispatch_until is not None
            else _dispatch
        )
        self.round = round_no
        self.eligible = set(tasks(round_no))
        self.guests = tuple(guests)
        if not (1 <= slots_per_guest <= 3 and 1 <= max_workers <= 36):
            raise ValueError("Invalid solver capacity")
        if (
            not self.guests
            or len(set(self.guests)) != len(self.guests)
            or set(self.guests).intersection(
                os.getenv("ATLAS_CONTROL_GUESTS", "").split()
            )
            or any(not re.fullmatch(r"vm/tmp/solver[0-9]{2}", g) for g in self.guests)
        ):
            raise ValueError("Use distinct preflighted solver guests")
        self.slots = slots_per_guest
        self.maximum = min(slots_per_guest * len(self.guests), max_workers)
        self.condition = threading.Condition()
        self.pending = deque()
        self.running = {}
        self.admitted = set()
        self.blocked = {}
        self.done = set()
        self.isolated = set()
        self.usage = Counter()
        self.calls = Counter()
        self.seen = set()
        self.started = set()
        self.latencies = deque(maxlen=50)
        self.ramp = Ramp(self.maximum, time.monotonic())
        self.peak = 0
        self.active_sessions = 0
        self.peak_sessions = 0
        self.failures = 0
        self.last_log = self.last_sample = 0
        self.cooldown_until = 0.0
        self.closed = False
        self.stop_reason = None

    def __enter__(self):
        self.lock = (ROOT / "solver-pool.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with _ledger() as con:
                self.first = con.execute(
                    "SELECT coalesce(max(rowid),0) FROM calls"
                ).fetchone()[0]
            if self.price_sha256 is None:
                self.price_sha256 = digest(rates())
            elif self.price_sha256 != digest(read(ROOT / "rates.json")):
                raise RuntimeError("Price snapshot disagrees with coordinator")
            self.workers = ThreadPoolExecutor(max_workers=self.maximum)
            self.thread = threading.Thread(
                target=self._serve, name="atlas-solver-coordinator"
            )
            self.thread.start()
        except BaseException:
            self.lock.close()
            raise
        return self

    def __exit__(self, exc_type, *_):
        try:
            with self.condition:
                self.closed = True
                if exc_type is not None:
                    self.stop_reason = "coordinator_exception"
                self.condition.notify_all()
            self.thread.join()
            self.workers.shutdown(wait=True)
        finally:
            self.lock.close()

    def admit(self, eid):
        if eid not in self.eligible:
            raise ValueError("Unexpected lineage")
        _check(eid)
        with self.condition:
            if self.closed or eid in self.admitted:
                raise ValueError("Duplicate or late admission")
            # Separate the Pi and OpenCode requests to each model across guests.
            rows = sorted(
                (trial(rid) for rid in run_ids(eid)),
                key=lambda row: row["cell"].split("-")[-1],
            )
            self.admitted.add(eid)
            for row in rows:
                rid = row["id"]
                if row["status"] == "done":
                    self.done.add(rid)
                elif attempt := _attempt(row):
                    self.pending.append((rid, attempt))
                else:
                    self.blocked[rid] = row.get("reason") or row["status"]
            self.condition.notify_all()

    def ready(self, eid):
        with self.condition:
            return eid in self.admitted and all(
                r in self.done or r in self.blocked for r in run_ids(eid)
            )

    def wait(self, eid, timeout=None):
        with self.condition:
            if eid not in self.admitted:
                raise ValueError("Unknown admission")
            return self.condition.wait_for(lambda: self.ready(eid), timeout=timeout)

    def drain(self):
        with self.condition:
            self.condition.wait_for(lambda: not self.running and not self.pending)
            return self.blocked.copy()

    def stats(self):
        with self.condition:
            return dict(
                round=self.round,
                admitted=len(self.admitted),
                graded=len(self.done),
                active=len(self.running),
                peak=self.peak,
                queued=len(self.pending),
                cooldown_s=max(0, ceil(self.cooldown_until - time.monotonic())),
                active_sessions=self.active_sessions,
                peak_sessions=self.peak_sessions,
                cap=min(
                    self.ramp.cap, (len(self.guests) - len(self.isolated)) * self.slots
                ),
                quarantined=sorted(self.isolated),
                failures=self.failures,
                blocked=len(self.blocked),
                outcomes=dict(self.calls),
                stop=self.stop_reason,
                latency_p50_s=round(median(self.latencies), 2)
                if self.latencies
                else None,
            )

    def _sample(self, when):
        # Keep the read lock short. An earlier row can settle after a later one.
        try:
            with _ledger() as con:
                rows = con.execute(
                    "SELECT rowid,run,ts,finish,status FROM calls WHERE rowid>?",
                    (self.first,),
                ).fetchall()
        except sqlite3.OperationalError:
            return 0, "ledger_contention"
        good = bad = 0
        throttle = False
        for key, rid, start, end, status in rows:
            self.started.add(rid)
            if key in self.seen or not end:
                continue
            self.seen.add(key)
            self.calls[status] += 1
            if status in {"401", "402", "403"}:
                self.stop_reason = "provider_authorization"
            if status == "200":
                good += 1
                self.latencies.append(
                    (
                        datetime.fromisoformat(end) - datetime.fromisoformat(start)
                    ).total_seconds()
                )
            elif status == "429":
                throttle = True
            else:
                bad += 1
        if throttle:
            return good, "provider_429"
        if bad >= 2 and bad >= good / 5:
            return good, "provider_errors"
        if good and len(self.latencies) >= 12:
            p90 = sorted(self.latencies)[ceil(0.9 * len(self.latencies)) - 1]
            if median(self.latencies) > 30 or p90 > 75:
                return good, "provider_latency"
        # Busy guests can stall before a provider call is ever made.
        if any(
            when - start > 75 and rid not in self.started
            for rid, _, _, start in self.running.values()
        ):
            return good, "guest_startup"
        return good, None

    def _finish(self, future):
        rid, attempt, guest, _ = self.running[future]
        try:
            status = future.result()
        except Exception as exc:
            status = type(exc).__name__
        if status == DEADLINE:
            self.stop_reason = self.stop_reason or DEADLINE
            self.blocked[rid] = DEADLINE
            return
        if status == "unhealthy":
            self.isolated.add(guest)
            self.pending.appendleft((rid, attempt))
            print(now(), "Solver guest quarantined before dispatch", guest, flush=True)
            return
        row = trial(rid)
        if row["status"] == "done":
            self.done.add(rid)
            if status != "returned":
                print(
                    now(), "Retaining grade after worker issue", rid, status, flush=True
                )
            return
        self.failures += 1
        reason = row.get("reason") or status
        if set(reason.split(",")) & FATAL:
            self.stop_reason = "authorization_or_budget"
        if reason in ("TimeoutExpired", "CalledProcessError"):
            self.isolated.add(guest)
        if status == "returned" and attempt == 1 and _attempt(row) == 2:
            self.pending.append((rid, 2))
            print(
                now(),
                "One retry for ungraded infrastructure failure",
                rid,
                reason,
                flush=True,
            )
        else:
            self.blocked[rid] = reason
            print(now(), "Blocked ungraded solver", rid, reason, status, flush=True)

    def _tick(self):
        when = time.monotonic()
        active = len(self.running)
        previous = self.ramp.cap
        isolated = len(self.isolated)
        failures = self.failures
        for future in list(self.running):
            if future.done():
                self._finish(future)
                del self.running[future]
        good, pressure = 0, None
        if active and (not self.running or when - self.last_sample >= 2):
            good, pressure = self._sample(when)
            self.last_sample = when
        if len(self.isolated) > isolated or self.failures > failures:
            pressure = pressure or "infrastructure"
        if pressure == "provider_429":
            self.cooldown_until = when + THROTTLE_COOLDOWN_S
        self.ramp.update(when, active, good, pressure)
        if len(self.isolated) == len(self.guests):
            self.stop_reason = "no_healthy_guests"
        if self.pending and expired(self.dispatch_until):
            self.stop_reason = self.stop_reason or DEADLINE
        if self.stop_reason:
            self.blocked.update((rid, self.stop_reason) for rid, _ in self.pending)
            self.pending.clear()
        counts = Counter(guest for _, _, guest, _ in self.running.values())
        while (
            self.pending
            and when >= self.cooldown_until
            and len(self.running) < self.ramp.cap
        ):
            available = [
                g
                for g in self.guests
                if g not in self.isolated and counts[g] < self.slots
            ]
            if not available:
                break
            guest = min(available, key=lambda g: (counts[g], self.usage[g]))
            rid, attempt = self.pending[0]
            job = self.workers.submit(
                self.dispatch, rid, attempt, guest, self.price_sha256
            )
            self.running[job] = (rid, attempt, guest, when)
            self.pending.popleft()
            counts[guest] += 1
            self.usage[guest] += 1
        self.active_sessions = 0
        for rid, _, _, _ in self.running.values():
            try:
                self.active_sessions += trial(rid)["status"] == "running"
            except FileNotFoundError:
                pass  # Attempt rollover in run_one.
        self.peak_sessions = max(self.peak_sessions, self.active_sessions)
        self.peak = max(self.peak, len(self.running))
        if (
            previous != self.ramp.cap
            or active != len(self.running)
            or (self.running and when - self.last_log >= 30)
        ):
            print(
                now(),
                "Solver pool",
                json.dumps(self.stats()),
                pressure or "",
                flush=True,
            )
            self.last_log = when

    def _serve(self):
        with self.condition:
            while not self.closed or self.running or self.pending:
                try:
                    self._tick()
                except Exception as exc:
                    # Fail closed on coordinator errors, but never interrupt a
                    # running worker or turn an existing grade into a retry.
                    self.stop_reason = "pool_" + type(exc).__name__
                    print(
                        now(), "Solver coordinator paused", self.stop_reason, flush=True
                    )
                    self.blocked.update(
                        (rid, self.stop_reason) for rid, _ in self.pending
                    )
                    self.pending.clear()
                    for future in list(self.running):
                        if future.done():
                            rid = self.running.pop(future)[0]
                            self.blocked[rid] = self.stop_reason
                self.condition.notify_all()
                if not self.closed or self.pending or self.running:
                    self.condition.wait(
                        timeout=1 if self.running or self.pending else None
                    )


if __name__ == "__main__":
    _worker(sys.argv[1], int(sys.argv[2]))
