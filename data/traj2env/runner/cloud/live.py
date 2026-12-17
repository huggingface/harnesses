"""Read-only, provisional campaign telemetry. Never select parents or admit work."""

from __future__ import annotations

import heapq
import json
import math
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from statistics import median

from atlas.evolution import plan
from atlas.evolution.journal import DURABLE
from atlas.meter import DB
from atlas.spec import CELLS, digest, now, read

WINDOW_S = 300
PER_ROUND = len(plan.FAMILIES) * len(plan.CHOICES) * len(CELLS)


def _time(value):
    point = datetime.fromisoformat(value)
    if point.tzinfo is None:
        raise ValueError("Unzoned timestamp")
    return point.astimezone(UTC)


def _p90(values):
    return sorted(values)[math.ceil(len(values) * 0.9) - 1]


def _provider(ids, at):
    """Use settled calls in this round only. Release the read lock before analysis."""
    start = at - timedelta(seconds=WINDOW_S)
    marks = ",".join("?" for _ in ids)
    try:
        with closing(
            sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True, timeout=0.05)
        ) as db:
            rows = db.execute(
                f"SELECT ts,finish,status FROM calls WHERE run IN ({marks}) AND finish>=?",
                (*ids, start.strftime("%Y-%m-%dT%H:%M:%S")),
            ).fetchall()
    except sqlite3.Error:
        return dict(window_s=WINDOW_S, unavailable=True)
    latency = []
    count = throttle = errors = 0
    for sent, finish, status in rows:
        end = _time(finish)
        if not start <= end <= at:
            continue
        count += 1
        throttle += status == "429"
        errors += status == "transport_error" or status.startswith("5")
        if status == "200":
            delay = (end - _time(sent)).total_seconds()
            if delay >= 0:
                latency.append(delay)
    return dict(
        window_s=WINDOW_S,
        settled=count,
        http_429=throttle,
        fraction_429=round(throttle / count, 5) if count else None,
        transport_or_5xx=errors,
        successes=len(latency),
        latency_p50_s=round(median(latency), 2) if latency else None,
        latency_p90_s=round(_p90(latency), 2) if latency else None,
    )


def _claims(ids):
    """Count assignment identities, not files. Open claims need not be active."""
    directory = DURABLE / "pool"
    if not directory.is_dir():
        return dict(unavailable=True)
    assigned = set()
    closed = invalid = 0
    for rid in ids:
        folder = directory / rid
        for path in folder.glob("*-assigned.json"):
            try:
                claim = read(path)
                attempt = claim["attempt"]
                if (
                    claim["id"] != rid
                    or attempt not in (1, 2)
                    or path.name != f"{attempt}-assigned.json"
                ):
                    invalid += 1
                    continue
                assigned.add((rid, attempt))
                end = folder / f"{attempt}-finished.json"
                if end.is_file():
                    if read(end)["assignment"] == digest(claim):
                        closed += 1
                    else:
                        invalid += 1
            except (OSError, ValueError, KeyError, TypeError):
                invalid += 1  # An exclusive-write receipt may still be flushing.
    return dict(
        assigned=len(assigned),
        trials=len({rid for rid, _ in assigned}),
        retries=sum(k == 2 for _, k in assigned),
        finished=closed,
        open=len(assigned) - closed,
        unverified=invalid,
    )


def _history(n):
    durations = {cell: [] for cell in CELLS}
    lags = []
    for i in range(1, n):
        frozen = read(plan.SELECTION / f"round-{i}.json")
        scores = {x["id"]: x["cell_rewards"] for x in frozen["scores"]}
        ids = plan.tasks(i)
        if frozen["round"] != i or set(scores) != set(ids):
            raise ValueError("Incomplete frozen round")
        for eid in ids:
            for rid in plan.run_ids(eid):
                row = plan.trial(rid)
                cell = row["cell"]
                if (
                    row["status"] != "done"
                    or row["reward"] not in (0, 1)
                    or scores[eid][cell] != row["reward"]
                ):
                    raise ValueError("Frozen grade mismatch")
                seconds = row.get("elapsed_s")
                if seconds and math.isfinite(seconds) and seconds > 0:
                    durations[cell].append(seconds)
    for path in (plan.BASE / "performance").glob("*.json"):
        job = read(path)
        if (
            digest(job) != path.stem
            or job["round"] >= n
            or job.get("blocked")
            or job["solvers"]["graded"] != PER_ROUND
        ):
            continue
        for call in job["admissions"]:
            if not call["code"]:
                lag = (_time(call["finished"]) - _time(job["started"])).total_seconds()
                if lag > 0:
                    lags.append(lag)
    return durations, lags


def _makespan(cap, active, pending, cooldown):
    # When the cap drops below current occupancy, release the first new slot
    # only after the excess active sessions have drained.
    slots = sorted(active)[-cap:] + [0] * max(0, cap - len(active))
    heapq.heapify(slots)
    for release, duration in pending:
        heapq.heapreplace(slots, max(slots[0], release, cooldown) + duration)
    return math.ceil(max(slots))


def _eta(n, stats, rows, unadmitted, durations, lags, at, started, blocked):
    cap = stats.get("cap")
    if cap is None:
        cap = sum(r["status"] == "running" for r in rows) or None
    missing = PER_ROUND - len(rows)
    remaining = [row for row in rows if row["status"] != "done"]
    stopped = (
        stats.get("stop")
        or stats.get("blocked")
        or any(row["env"] in blocked for row in remaining)
    )
    unknown = not cap or cap < 1 or not all(durations.values()) or stopped
    age = max(0, (at - _time(started)).total_seconds()) if started else 0

    def forecast(quantile):
        def residual(values, elapsed):
            # For an episode already longer than all comparable runs, assume
            # another typical full duration instead of predicting zero.
            tail = [v - elapsed for v in values if v > elapsed]
            return quantile(tail or values)

        active, pending = [], []
        admitted = None if remaining else 0
        if remaining and not unknown:
            for row in remaining:
                history = durations[row["cell"]]
                if row["status"] == "running" and row.get("started_at"):
                    elapsed = max(0, (at - _time(row["started_at"])).total_seconds())
                    active.append(residual(history, elapsed))
                else:
                    pending.append((0, quantile(history)))
            admitted = _makespan(cap, active, pending, stats.get("cooldown_s", 0))
        whole = admitted
        if missing:
            whole = None
            if not unknown and lags and not blocked:
                release = residual(lags, age)
                pending.extend(
                    (release, quantile(durations[rid.split("--by--")[1]]))
                    for rid in unadmitted
                )
                whole = _makespan(cap, active, pending, stats.get("cooldown_s", 0))
        total = whole
        if n < plan.ROUNDS:
            total = None
            if whole is not None and not unknown and lags:
                lead = quantile(lags)
                future = [(lead, quantile(seq)) for seq in durations.values()] * (
                    PER_ROUND // len(CELLS)
                )
                total = whole + (plan.ROUNDS - n) * _makespan(cap, [], future, 0)
        return dict(admitted_s=admitted, round_s=whole, experiment_s=total)

    return dict(
        **forecast(median),
        slower=forecast(_p90),
        basis=dict(
            frozen_rounds=n - 1,
            per_cell_min=min(map(len, durations.values())),
            admission_samples=len(lags),
            fixed_cap=cap,
            cap_source="pool" if stats.get("cap") is not None else "running records",
        ),
        uncertainty="Median and slower p90 per-cell scenarios, not confidence bounds. Conditional on continued service and successful admission. Overruns use a fresh duration. Excludes retries, barrier overhead, replay and release. Null means missing data or blocked work.",
    )


def snapshot(
    n,
    stats=None,
    *,
    reviewers=None,
    peak_reviewers=None,
    started=None,
    blocked=None,
    at=None,
):
    """Collect a compact activity sample without changing or blocking dispatch."""
    stats = stats or {}
    stamp = at or now()
    try:
        point = _time(stamp)
        ids = plan.tasks(n)
        durations, lags = _history(n)
        if stats.get("round", n) != n:
            raise ValueError("Unrelated solver sample")
        rows, unadmitted = [], []
        admitted = evaluated = 0
        for eid in ids:
            path = plan.RECORDS / (eid + ".json")
            if not path.is_file():
                unadmitted.extend(plan.run_ids(eid))
                continue
            receipt = read(path)
            if receipt["id"] != eid or not receipt["gate"]["all_controls_passed"]:
                raise ValueError("Unexpected admission record")
            if started and receipt.get("created_at"):
                created = _time(receipt["created_at"])
                if _time(started) < created <= point:
                    lags.append((created - _time(started)).total_seconds())
            admitted += 1
            group = [plan.trial(rid) for rid in plan.run_ids(eid)]
            if any(
                row["status"] == "done" and row["reward"] not in (0, 1) for row in group
            ):
                raise ValueError("Invalid grade")
            evaluated += all(row["status"] == "done" for row in group)
            rows.extend(group)
        graded = sum(r["status"] == "done" for r in rows)
        total = (n - 1) * PER_ROUND + graded
        current = [rid for eid in ids for rid in plan.run_ids(eid)]
        return dict(
            at=stamp,
            round=n,
            current=dict(
                admitted=admitted,
                evaluated=evaluated,
                graded=graded,
                remaining_admitted=len(rows) - graded,
                remaining=PER_ROUND - graded,
                marked_running=sum(r["status"] == "running" for r in rows),
                failed_ungraded=sum(r["status"] == "failed" for r in rows),
            ),
            experiment=dict(
                completed_rounds=n - 1 + int(graded == PER_ROUND),
                admitted=(n - 1) * len(ids) + admitted,
                evaluated=(n - 1) * len(ids) + evaluated,
                graded=total,
                remaining=PER_ROUND * plan.ROUNDS - total,
            ),
            concurrency=dict(
                reviewers=reviewers,
                peak_reviewers=peak_reviewers,
                solvers=stats.get("active_sessions"),
                peak_solvers=stats.get("peak_sessions"),
                assigned_workers=stats.get("active"),
                cap=stats.get("cap"),
                cooldown_s=stats.get("cooldown_s"),
                queued=stats.get("queued"),
                quarantined=len(stats.get("quarantined", [])),
                blocked=stats.get("blocked"),
                stopped=stats.get("stop"),
            ),
            claims=_claims(current),
            provider=_provider(current, point),
            eta=_eta(
                n,
                stats,
                rows,
                unadmitted,
                durations,
                lags,
                point,
                started,
                set(blocked or ()),
            ),
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AssertionError,
        OverflowError,
        IndexError,
        AttributeError,
    ) as error:
        return dict(at=stamp, round=n, unavailable=type(error).__name__)


if __name__ == "__main__":
    print(json.dumps(snapshot(int(sys.argv[1])), allow_nan=False))
