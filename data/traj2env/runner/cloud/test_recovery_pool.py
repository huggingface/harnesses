"""Offline recovery, provider Retry-After and dispatcher cooldown checks."""

from concurrent.futures import Future
from email.utils import formatdate
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from atlas import meter, proxy
from atlas.evolution import journal, recover
from atlas.spec import CELLS, digest, read, save
from cloud import solver_pool as pool


@pytest.fixture
def completed(tmp_path, monkeypatch):
    root, durable = tmp_path / "private", tmp_path / "durable"
    base = root / "evolution"
    db = root / "usage.sqlite"
    monkeypatch.setattr(journal, "ROOT", root)
    monkeypatch.setattr(journal, "DURABLE", durable)
    monkeypatch.setattr(recover, "DURABLE", durable)
    monkeypatch.setattr(recover, "JOURNAL", durable / "provider-events.jsonl")
    monkeypatch.setattr(recover, "BASE", base)
    monkeypatch.setattr(recover, "RECORDS", base / "receipts")
    monkeypatch.setattr(recover, "BUNDLES", base / "tasks")
    monkeypatch.setattr(recover, "TRIALS", base / "runs")
    monkeypatch.setattr(meter, "DB", db)
    monkeypatch.setattr(recover, "transaction", lambda: meter.transaction(db))
    monkeypatch.setattr(recover, "totals", lambda rid: meter.totals(rid, db=db))
    eid = "queue--ts-a"
    rid = eid + "--by--pi-qwen"
    folder = recover.TRIALS / rid
    save(recover.RECORDS / (eid + ".json"), {})
    (recover.BUNDLES / eid).mkdir(parents=True)
    provider = dict(
        provider=meter.PROVIDER,
        pricing={"input": 0.1, "output": 0.2},
        context_length=100000,
    )
    cid = meter.reserve(rid, CELLS["pi-qwen"][1], provider, 32768, db=db)
    cost = meter.settle(cid, "200", dict(prompt_tokens=5, completion_tokens=10), db=db)
    trace = {"session_id": "test"}
    save(folder / "trajectory.json", trace)
    save(folder / "checks.json", {})
    save(folder / "harness.json", {})
    save(folder / "verifier.json", {"reward": 0})
    save(
        folder / "record.json",
        dict(
            id=rid, status="done", reward=0, trace_sha256=digest(trace), cost_usd=cost
        ),
    )
    journal.archive(folder)
    return folder


def test_restore_done_and_interrupted(completed):
    record = completed / "record.json"
    grade = read(record)
    recover.restore()
    assert read(record) == grade
    save(record, dict(grade, status="running"))
    recover.restore()
    assert read(record) == grade


@pytest.mark.parametrize(
    "name", ["record", "trajectory", "checks", "verifier", "harness"]
)
def test_conflicting_done_archive_is_not_overwritten(completed, name):
    path = completed / (name + ".json")
    changed = dict(read(path), conflict=True)
    save(path, changed)
    with pytest.raises(ValueError, match="Conflicting completed archive"):
        recover.restore()
    assert read(path) == changed


@pytest.mark.parametrize(
    "header, expected",
    [
        (None, 2),
        ("", 2),
        ("0", 2),
        ("-1", 2),
        ("NaN", 2),
        ("inf", 2),
        ("bad", 2),
        ("9", 9),
        ("3.5", 3.5),
        ("999", 25),
        (formatdate(1700000013, usegmt=True), 13),
        (formatdate(1699999990, usegmt=True), 2),
    ],
)
def test_retry_after_is_bounded(monkeypatch, header, expected):
    monkeypatch.setattr(proxy, "time", SimpleNamespace(time=lambda: 1700000000))
    assert proxy._backoff_seconds(0, header) == expected
    assert proxy._backoff_seconds(1, header) == max(4, expected)


def test_429_cooldown_extends_without_interrupting_work(monkeypatch):
    clock = [100]
    guest = "vm/tmp/solver01"
    monkeypatch.setenv("ATLAS_CONTROL_GUESTS", "vm/tmp/control01")
    monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(pool, "trial", lambda rid: {"status": "running"})
    p = pool.SolverPool(1, [guest])
    active = Future()
    p.running[active] = ("working", 1, guest, 99)
    p.pending.append(("next", 1))
    submit = Mock(return_value=Future())
    p.workers = SimpleNamespace(submit=submit)
    p._sample = lambda when: (0, "provider_429" if when <= 104 else None)
    for clock[0] in (100, 104, 106, 109):
        p._tick()
        assert p.stats()["cooldown_s"] > 0
        submit.assert_not_called()
        assert active in p.running and not active.done()
    clock[0] = 110
    p._tick()
    submit.assert_called_once_with(pool._dispatch, "next", 1, guest, None)
    assert p.stats()["cooldown_s"] == 0
    assert active in p.running and not active.done()
