"""Offline concurrency, recovery, guest isolation and budget regression tests."""

import sqlite3
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from atlas import meter
from atlas.evolution import journal, plan, recover, rounds
from atlas.spec import CELLS, digest, read, save
from cloud import solver_pool as pool

GUESTS = [f"vm/tmp/solver{i:02d}" for i in range(1, 13)]
EID = "queue--ts-a"


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    for source in (pool, journal):
        monkeypatch.setattr(source, "ROOT", tmp_path)
        monkeypatch.setattr(source, "DURABLE", tmp_path / "durable")
    for source in (pool, plan, rounds):
        monkeypatch.setattr(source, "TRIALS", tmp_path / "trials")
    monkeypatch.setattr(pool, "DB", tmp_path / "usage.sqlite")
    save(tmp_path / "rates.json", {"test": True})
    monkeypatch.setattr(pool, "rates", lambda: {"test": True})
    monkeypatch.setattr(pool, "_check", lambda eid: None)
    monkeypatch.setitem(
        sys.modules, "cloud.guest_pool", SimpleNamespace(healthy=lambda guest: True)
    )
    monkeypatch.setenv("ATLAS_CONTROL_GUESTS", "vm/tmp/control01")
    with meter.transaction(pool.DB):
        pass
    return tmp_path


def record(rid, status, attempt=1, **kwargs):
    row = plan.trial(rid)
    row.update(status=status, attempt=attempt, **kwargs)
    save(pool.TRIALS / rid / "record.json", row)
    return row


def test_ramp_and_backoff():
    r = pool.Ramp(36, 100)
    assert r.cap == 12
    assert r.update(120, 6, 40) == 12  # Don't skip a load plateau.
    assert r.update(121, 12, 8) == 18
    assert r.update(123, 18, 14) == 18
    assert r.update(140, 18, 3) == 24
    assert r.update(160, 24, 16) == 36
    assert r.update(161, 36, pressure="provider_429") == 24
    assert r.update(162, 36, pressure="provider_429") == 24
    assert r.update(180, 24, pressure="guest_startup") == 18
    assert r.update(200, 18, pressure="provider_latency") == 12
    assert r.update(220, 12, pressure="ledger_contention") == 6
    assert r.update(240, 6, 6) == 12


def test_ledger_pressure_and_out_of_order_settlement(sandbox):
    p = pool.SolverPool(1, GUESTS)
    p.first = 0
    with sqlite3.connect(pool.DB) as con:
        con.executemany(
            "INSERT INTO calls (cid,run,ts,finish,status) VALUES (?,?,?,?,?)",
            [
                ("1", "r", "2026-01-01T10:00:00Z", None, "inflight"),
                ("2", "r", "2026-01-01T10:00:05Z", "2026-01-01T10:00:08Z", "429"),
            ],
        )
    assert p._sample(10) == (0, "provider_429")
    with sqlite3.connect(pool.DB) as con:
        con.execute(
            "UPDATE calls SET status='200',finish='2026-01-01T10:00:10Z' WHERE cid='1'"
        )
    assert p._sample(20) == (1, None)
    assert p._sample(25) == (0, None)
    assert p.calls == {"429": 1, "200": 1}
    with sqlite3.connect(pool.DB) as con:
        con.executemany(
            "INSERT INTO calls (cid,run,ts,finish,status) VALUES (?,?,?,?,?)",
            [
                (str(i), "r", "2026-01-01T10:00:00Z", "2026-01-01T10:01:25Z", "200")
                for i in range(3, 18)
            ],
        )
    assert p._sample(30) == (15, "provider_latency")


def test_six_variants_locked_assignments(sandbox, monkeypatch):
    lock = threading.Lock()
    started = threading.Event()
    release = threading.Event()
    assignments = []

    def worker(command, cwd, env, check):
        with lock:
            assert command[-1] == "1"
            rid = command[-2]
            guest = command[4].removesuffix("/docker.env")
            assert guest in GUESTS and env["CUDA_VISIBLE_DEVICES"] == ""
            assignments.append((rid, guest))
            record(rid, "running")
            if len(assignments) == 12:
                started.set()
        assert release.wait(10)
        record(rid, "done", reward=0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pool.subprocess, "run", worker)
    with pool.SolverPool(1, GUESTS) as p:
        with pytest.raises(BlockingIOError), pool.SolverPool(1, GUESTS):
            pass
        for eid in plan.tasks(1):
            p.admit(eid)
        with pytest.raises(ValueError):
            p.admit(EID)
        with pytest.raises(ValueError):
            p.admit("telemetry--ts-ba")
        try:
            assert started.wait(8)
            assert not p.wait(EID, 0)
            assert len({g for _, g in assignments}) == 12
        finally:
            release.set()
        assert p.wait(EID, 15)
        assert not p.drain()
        assert all(p.ready(eid) for eid in plan.tasks(1))
        assert p.stats()["graded"] == 36
    assert len({rid for rid, _ in assignments}) == len(assignments) == 36
    for rid, guest in assignments:
        folder = pool.DURABLE / "pool" / rid
        claim = read(folder / "1-assigned.json")
        receipt = read(folder / "1-finished.json")
        assert claim["guest"] == guest
        assert receipt["assignment"] == digest(claim)
        assert receipt["record"] == digest(plan.trial(rid))
        assert plan.trial(rid)["reward"] == 0


def test_failure_isolation_and_selective_retry(sandbox, monkeypatch):
    done, guest_error, transport, unresolved, unknown, healthy = plan.run_ids(EID)
    record(done, "done", reward=0)
    record(unknown, "failed", reason="manager interruption before archived submission")
    seen = []

    def worker(command, **kwargs):
        rid = command[-2]
        n = int(command[-1])
        seen.append((rid, n, command[4]))
        if rid == guest_error and n == 1:
            record(
                rid,
                "failed",
                n,
                reason="TimeoutExpired",
                requests=0,
                cost_usd=0,
                reserved_usd=0,
                prompt_tokens=0,
                completion_tokens=0,
            )
        elif rid == unresolved or (rid == transport and n == 1):
            record(rid, "failed", n, reason="ReadTimeout,RemoteProtocolError")
        else:
            record(rid, "done", n, reward=1)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pool.subprocess, "run", worker)
    with pool.SolverPool(1, GUESTS) as p:
        p.admit(EID)
        assert set(p.drain()) == {unknown, unresolved}
        assert p.ready(EID)
        assert len(p.stats()["quarantined"]) == 1
    assert Counter(r for r, _, _ in seen) == {
        guest_error: 2,
        transport: 2,
        healthy: 1,
        unresolved: 2,
    }
    assert len({g for rid, _, g in seen if rid == guest_error}) == 2
    assert plan.trial(done)["reward"] == 0


def test_unsafe_record_or_existing_claim(sandbox, monkeypatch):
    rid = plan.run_ids(EID)[0]
    fake = {
        "id": rid,
        "status": "failed",
        "attempt": 1,
        "reason": "RemoteProtocolError",
    }
    assert pool._attempt(fake) == 2
    for delta in [
        {"reward": 0},
        {"status": "running"},
        {"attempt": 2},
        {"reason": "ReadError,unknown"},
    ]:
        assert pool._attempt({**fake, **delta}) is None
    save(pool.TRIALS / rid / "verifier.json", {"reward": 0})
    assert pool._attempt(fake) is None
    rid = plan.run_ids(EID)[1]
    pool._write(pool.DURABLE / "pool" / rid / "1-assigned.json", {"prior": True})
    monkeypatch.setattr(
        pool.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected launch")
    )
    with pytest.raises(FileExistsError):
        pool._dispatch(rid, 1, GUESTS[0], digest({"test": True}))
    with sqlite3.connect(pool.DB) as con:
        con.execute("INSERT INTO calls(cid,run) VALUES('prior',?)", (rid,))
    assert pool._dispatch(rid, 1, GUESTS[0], digest({"test": True})) == "prior_usage"


def test_unhealthy_guest_and_budget_stop(sandbox, monkeypatch):
    attempted = []

    def worker(command, **kwargs):
        attempted.append(command[4])
        record(command[-2], "failed", reason="budget_limit")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pool.subprocess, "run", worker)
    monkeypatch.setattr(
        sys.modules["cloud.guest_pool"], "healthy", lambda g: g != GUESTS[0]
    )
    with pool.SolverPool(1, GUESTS, max_workers=1) as p:
        p.admit(EID)
        assert len(p.drain()) == 6
        assert p.stats()["stop"] == "authorization_or_budget"
    assert attempted == [GUESTS[1] + "/docker.env"]


def test_shared_meter_six_by_six(sandbox, monkeypatch):
    monkeypatch.setattr(meter, "DB", pool.DB)
    provider = dict(
        provider="deepinfra",
        pricing={"input": 0.1, "output": 0.2},
        context_length=100000,
    )

    def pair(rid):
        key = rid.split("--by--")[1]
        cid = meter.reserve(rid, CELLS[key][1], provider, 32768, db=pool.DB)
        meter.settle(
            cid, "200", dict(prompt_tokens=5, completion_tokens=10), db=pool.DB
        )
        return cid

    ids = [rid for eid in plan.tasks(1) for rid in plan.run_ids(eid)]
    with ThreadPoolExecutor(max_workers=36) as workers:
        sent = set(workers.map(pair, ids))
    logs = [
        recover.provider_records(p) for p in (pool.DURABLE / "requests").glob("*.jsonl")
    ]
    assert len(logs) == 6 and all(len(group) == 6 for group in logs)
    assert sent == set().union(*(row.keys() for row in logs))
    totals = meter.totals(db=pool.DB)
    assert totals["requests"] == 36 and totals["reserved_usd"] == 0
    assert totals["spent_usd"] == pytest.approx(36 * 2.5e-6)


def test_price_bound_to_coordinator(sandbox, monkeypatch):
    monkeypatch.setattr(pool, "rates", lambda: pytest.fail("Unexpected rate request"))
    with (
        pytest.raises(RuntimeError, match="Price snapshot"),
        pool.SolverPool(1, GUESTS, price_sha256=digest({"tampered": True})),
    ):
        pass
    with pool.SolverPool(1, GUESTS, price_sha256=digest({"test": True})) as p:
        assert not p.drain()


@pytest.mark.parametrize("graded", [True, False])
def test_deadline_preserves_active_attempt_and_defers_fresh_or_retry_work(
    sandbox, monkeypatch, graded
):
    clock = [100]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    launched = []

    def worker(command, **kwargs):
        rid = command[-2]
        launched.append((rid, int(command[-1])))
        record(rid, "running")
        clock[0] = 110
        if graded:
            record(rid, "done", reward=0)
        else:
            record(rid, "failed", reason="ReadTimeout")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pool.subprocess, "run", worker)
    with pool.SolverPool(1, GUESTS, max_workers=1, dispatch_until=110) as p:
        p.admit(EID)
        assert p.wait(EID, 10)
        blocked = p.drain()
        assert p.stats()["stop"] == pool.DEADLINE
        assert p.stats()["graded"] == int(graded)
        assert p.stats()["failures"] == int(not graded)
    assert len(launched) == 1 and launched[0][1] == 1
    assert len(blocked) == 6 - int(graded) and set(blocked.values()) == {pool.DEADLINE}
    rid = launched[0][0]
    assert (pool.DURABLE / "pool" / rid / "1-finished.json").is_file()
    assert len(list((pool.DURABLE / "pool").glob("*/*-assigned.json"))) == 1
    if graded:
        assert plan.trial(rid)["reward"] == 0 and rid not in blocked
    else:
        assert pool._attempt(plan.trial(rid)) == 2


def test_preflight_crossing_cutoff_does_not_consume_claim(sandbox, monkeypatch):
    clock = [100]
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def probe(guest):
        clock[0] = 110
        return True

    monkeypatch.setattr(sys.modules["cloud.guest_pool"], "healthy", probe)
    monkeypatch.setattr(
        pool.subprocess, "run", lambda *a, **kw: pytest.fail("late solver")
    )
    with pool.SolverPool(1, GUESTS, max_workers=1, dispatch_until=110) as p:
        p.admit(EID)
        assert p.wait(EID, 10)
        assert p.drain() == dict.fromkeys(plan.run_ids(EID), pool.DEADLINE)
        assert p.stats()["failures"] == 0
    assert not (pool.DURABLE / "pool").exists()
