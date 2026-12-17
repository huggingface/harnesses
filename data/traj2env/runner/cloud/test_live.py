"""Private, synthetic live telemetry fixtures. No sockets or real job state."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from atlas import meter
from atlas.evolution import plan
from atlas.spec import CELLS, digest, read, save
from cloud import live


def stamp(offset):
    return (
        (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=offset))
        .isoformat()
        .replace("+00:00", "Z")
    )


def admit(eid, when=1020):
    save(
        plan.RECORDS / (eid + ".json"),
        dict(id=eid, created_at=stamp(when), gate=dict(all_controls_passed=True)),
    )


def record(rid, status, seconds=100):
    eid, cell = rid.split("--by--")
    data = dict(
        id=rid, env=eid, cell=cell, status=status, attempt=1, started_at=stamp(1040)
    )
    if status == "done":
        data.update(reward=0, elapsed_s=seconds)
    save(plan.TRIALS / rid / "record.json", data)


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "DB", tmp_path / "ledger.sqlite")
    monkeypatch.setattr(live, "DURABLE", tmp_path / "durable")
    monkeypatch.setattr(plan, "BASE", tmp_path)
    for key in ("SELECTION", "TRIALS", "RECORDS"):
        monkeypatch.setattr(plan, key, tmp_path / key)
    frozen = dict(round=1, scores=[], selected={})
    for eid in plan.tasks(1):
        for rid in plan.run_ids(eid):
            record(rid, "done")
        frozen["scores"].append(dict(id=eid, cell_rewards=dict.fromkeys(CELLS, 0)))
        frozen["selected"][plan.parse(eid)[0]] = eid
    save(plan.SELECTION / "round-1.json", frozen)
    first, second, *_ = plan.tasks(2)
    admit(first)
    return first, second


def test_partial_cohort_and_scenario_eta(study):
    first, second = study
    for rid in plan.run_ids(first):
        record(rid, "done", 1)
    admit(second)
    record(plan.run_ids(second)[0], "running")
    stats = dict(cap=6, active=2, active_sessions=1, peak_sessions=4, queued=4)
    data = live.snapshot(
        2, stats, reviewers=2, peak_reviewers=5, started=stamp(1000), at=stamp(1060)
    )
    json.dumps(data, allow_nan=False)
    assert data["current"]["graded"] == 6
    assert data["current"]["admitted"] == 2
    assert data["current"]["evaluated"] == 1
    assert data["current"]["remaining_admitted"] == 6
    assert data["experiment"] == dict(
        completed_rounds=1, admitted=8, evaluated=7, graded=42, remaining=174
    )
    assert data["concurrency"]["solvers"] == 1
    assert data["concurrency"]["peak_reviewers"] == 5
    eta = data["eta"]
    assert eta["admitted_s"] == 100  # Partial, fast grades are never training data.
    assert eta["round_s"] == 500
    assert eta["experiment_s"] == 500 + 4 * 620
    assert eta["basis"]["per_cell_min"] == 6
    assert not live.DB.exists() and not live.DURABLE.exists()
    assert not (plan.SELECTION / "round-2.json").exists()


def test_no_admission_evidence_and_blocks(study):
    first, second = study
    opts = dict(stats=dict(cap=12), at=stamp(1060))
    data = live.snapshot(2, **opts)
    assert data["eta"]["admitted_s"] == 100
    assert data["eta"]["round_s"] is data["eta"]["experiment_s"] is None
    blocked = live.snapshot(
        2, **opts, blocked={second: "admission"}, started=stamp(1000)
    )
    assert blocked["eta"]["admitted_s"] == 100
    assert blocked["eta"]["round_s"] is None
    blocked = live.snapshot(2, **opts, blocked={first: "check"}, started=stamp(1000))
    assert blocked["eta"]["admitted_s"] is None
    failed = live.snapshot(2, dict(cap=12, blocked=1), started=stamp(1000))
    assert failed["eta"]["admitted_s"] is None


def test_existing_history_and_no_prior_evidence(study):
    first, _ = study
    job = dict(
        round=1,
        started=stamp(200),
        solvers=dict(graded=36),
        admissions=[dict(code=0, finished=stamp(225))],
        blocked={},
    )
    save(plan.BASE / "performance" / (digest(job) + ".json"), job)
    record(plan.run_ids(first)[0], "running")
    snap = live.snapshot(2, at=stamp(1060))
    assert snap["concurrency"]["solvers"] is None
    assert snap["eta"]["basis"]["cap_source"] == "running records"
    assert snap["eta"]["admitted_s"] == 580
    assert snap["eta"]["round_s"] == 3580
    assert live.snapshot(1, dict(cap=12))["eta"]["round_s"] is None
    assert live.snapshot(2, dict(round=1))["unavailable"] == "ValueError"


def test_unique_claims_and_short_window(study):
    first, _ = study
    rid = plan.run_ids(first)[0]
    folder = live.DURABLE / "pool" / rid
    for attempt in (1, 2):
        claim = dict(id=rid, attempt=attempt)
        save(folder / f"{attempt}-assigned.json", claim)
        if attempt == 1:
            save(folder / "1-finished.json", dict(assignment=digest(claim)))
    save(folder / "duplicate-assigned.json", claim)
    with meter.transaction(live.DB) as db:
        db.executemany(
            "INSERT INTO calls (cid,run,ts,finish,status) VALUES (?,?,?,?,?)",
            [
                ("1", rid, stamp(790), stamp(800), "200"),
                ("2", rid, stamp(790), stamp(810), "200"),
                ("3", rid, stamp(900), stamp(902), "429"),
                ("4", rid, stamp(901), stamp(903), "503"),
                ("5", rid, stamp(600), stamp(601), "429"),
                ("6", rid, stamp(999), None, "inflight"),
                ("7", "other", stamp(980), stamp(990), "429"),
                ("8", rid, stamp(998), stamp(1001), "429"),
            ],
        )
    info = live.snapshot(2, at=stamp(1000))
    assert info["claims"] == dict(
        assigned=2, trials=1, retries=1, finished=1, open=1, unverified=1
    )
    assert info["provider"] == dict(
        window_s=300,
        settled=4,
        successes=2,
        http_429=1,
        fraction_429=0.25,
        transport_or_5xx=1,
        latency_p50_s=15,
        latency_p90_s=20,
    )


def test_drain_honors_cap_and_cooldown():
    assert live._makespan(2, [8, 20, 10], [(0, 20)], 0) == 30
    assert live._makespan(2, [8, 20, 10], [(0, 20)], 15) == 35
    assert live._makespan(1, [2], [], 6) == 2


def test_conflicting_grade_does_not_drive_projection(study):
    rid = plan.run_ids(plan.tasks(1)[0])[0]
    path = plan.TRIALS / rid / "record.json"
    save(path, dict(read(path), reward=1))
    assert live.snapshot(2, dict(cap=12))["unavailable"] == "ValueError"
