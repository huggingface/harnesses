from itertools import count
from threading import Barrier, Event, Lock, current_thread
from types import SimpleNamespace
import pytest
from atlas.spec import save
from cloud import parallel_campaign as pc


@pytest.mark.parametrize("reject", [False, True, "deadline"])
def test_six_independent_admissions_before_selection(tmp_path, monkeypatch, reject):
    tasks = [s + "--ts-a" + b for s in ["queue", "catalog", "telemetry"] for b in "ab"]
    completed = set()
    seen = []
    barrier = Barrier(6, timeout=10)
    admitted = Event()

    def build(eid, guest, slot):
        assert str(slot % 3) == guest[-1]
        barrier.wait()
        if slot == 3:
            assert admitted.wait(timeout=10)
        if slot == 1 and reject:
            return dict(code=1)
        save(tmp_path / (eid + ".json"), {"id": eid})
        return dict(code=0)

    def select(n):
        seen.append(n)
        if n == 2:
            assert completed == set(tasks)
            return {"scores": [], "selected": {}}

    class Pool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stats(self):
            return {"active": 0}

        def admit(self, eid):
            assert eid not in completed and eid in durable
            completed.add(eid)
            admitted.set()

        def ready(self, eid):
            return eid in completed

        def drain(self):
            return {}

    durable = set()

    def backup():
        durable.update(f.stem for f in tmp_path.glob("*.json"))

    monkeypatch.setenv("ATLAS_SOLVER_GUESTS", "vm/tmp/solver00")
    monkeypatch.setenv(
        "ATLAS_CONTROL_GUESTS", " ".join(f"vm/tmp/control{i}" for i in range(3))
    )
    monkeypatch.setenv("ATLAS_REVIEW_PATH", str(tmp_path))
    monkeypatch.setenv("SOURCE_COMMIT", "test")
    (tmp_path / "port").write_text("1")
    (tmp_path / "local.key").write_text("mock")
    fake = dict(
        BASE=tmp_path,
        RECORDS=tmp_path,
        tasks=lambda n: tasks,
        freeze=select,
        active=lambda *a: 6,
        risk=lambda n: {"price_sha256": "test"},
        backup=backup,
        build=build,
        check_receipt=lambda *a: None,
        store_rejections=lambda eid: None,
        SolverPool=Pool,
        observe=lambda *args: None,
        audit=lambda: {"trials": 72, "controls": 60},
    )
    for k, v in fake.items():
        monkeypatch.setattr(pc, k, v)
    if reject == "deadline":
        # The cutoff passes after entering the round but before acquiring
        # any control slot. No review or parent selection may start.
        checks = count()
        monkeypatch.setattr(pc, "expired", lambda until: next(checks) > 0)
        monkeypatch.setattr(pc, "build", lambda *args: pytest.fail("late review"))
        with pytest.raises(pc.DrainDeadline):
            pc.run_level(2, "stub")
        assert seen == [1] and not completed
    elif reject:
        with pytest.raises(RuntimeError, match="before selection"):
            pc.run_level(2, "stub")
        assert seen == [1] and completed == set(tasks) - {tasks[1]}
    else:
        pc.run_level(2, "stub")
        assert seen == [1, 2]


def test_worst_cost_excludes_only_graded(monkeypatch):
    monkeypatch.setattr(pc, "tasks", lambda n: ["catalog--ts-aa"])
    monkeypatch.setattr(
        pc,
        "rates",
        lambda: {
            m: {"pricing": {"input": 0.1, "output": 0.2}, "context_length": 100000}
            for _, m in pc.CELLS.values()
        },
    )
    monkeypatch.setattr(pc, "totals", lambda: {"spent_usd": 4, "reserved_usd": 1})
    monkeypatch.setattr(pc, "hold", lambda: 32.34)

    def row(rid):
        return {
            "cell": rid.split("--by--")[1],
            "status": "done" if rid.endswith("-glm") else "pending",
        }

    monkeypatch.setattr(pc, "trial", row)
    result = pc.risk(2)
    assert result["round_upper_bound_usd"] == pytest.approx(
        4 * 48 * (100000 * 0.1 + 32768 * 0.2) / 1e6
    )
    assert result["remaining_usd"] == pytest.approx(412.66)


def test_capacity_prices_the_actual_mix_before_falling_back(monkeypatch):
    models = sorted({model for _, model in pc.CELLS.values()})
    assert len(models) == 3
    rates = {
        model: {"pricing": {"input": 1.0, "output": 0.1}, "context_length": size}
        for model, size in zip(models, (250000, 90000, 64000), strict=True)
    }
    monkeypatch.setattr(pc, "rates", lambda: rates)
    monkeypatch.setattr(pc, "hold", lambda: 32.34)
    account = {"spent_usd": 5, "reserved_usd": 1}
    monkeypatch.setattr(pc, "totals", lambda: account)
    monkeypatch.setattr(
        pc, "trial",
        lambda rid: {"cell": rid.split("--by--")[1], "status": "pending"},
    )
    whole = pc.risk(1)
    assert whole["round_upper_bound_usd"] < whole["remaining_usd"] < 36 * 12
    assert whole["capacity"] == 36
    account["reserved_usd"] = 310
    limited = pc.risk(1)
    assert limited["round_upper_bound_usd"] > limited["remaining_usd"]
    assert limited["capacity"] == 8
    account["reserved_usd"] = 410
    with pytest.raises(RuntimeError, match="worst case trial"):
        pc.risk(1)


def test_deadline_uses_outer_start_and_reserves_drain(monkeypatch):
    monkeypatch.delenv("ATLAS_JOB_STARTED_EPOCH", raising=False)
    monkeypatch.delenv("ATLAS_JOB_TIMEOUT_SECONDS", raising=False)
    assert pc.dispatch_deadline() is None
    monkeypatch.setattr(
        pc, "time", SimpleNamespace(monotonic=lambda: 200, time=lambda: 10000)
    )
    monkeypatch.setenv("ATLAS_JOB_STARTED_EPOCH", "9400")
    with pytest.raises(ValueError):
        pc.dispatch_deadline()
    monkeypatch.setenv("ATLAS_JOB_TIMEOUT_SECONDS", "14400")
    assert pc.dispatch_deadline() == 200 + 14400 - 600 - 22 * 60
    monkeypatch.setenv("ATLAS_JOB_STARTED_EPOCH", "10001")
    with pytest.raises(ValueError):
        pc.dispatch_deadline()


def test_expired_controller_seals_without_starting_or_reporting_complete(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pc, "SELECTION", tmp_path)
    monkeypatch.setenv("ATLAS_JOB_STARTED_EPOCH", "1")
    monkeypatch.setenv("ATLAS_JOB_TIMEOUT_SECONDS", "14400")
    monkeypatch.setenv("ATLAS_REVIEW_PATH", str(tmp_path))
    monkeypatch.setenv("ATLAS_GPU_CALIBRATION", "standin")
    monkeypatch.setattr(pc, "qualified", lambda path: "standin")
    monkeypatch.setattr(pc, "freeze", lambda n: pytest.fail("fresh round"))
    monkeypatch.setattr(pc, "report", lambda *a: pytest.fail("complete report"))
    sealed = []
    monkeypatch.setattr(pc, "seal", lambda done=False: sealed.append(done))
    pc.main()
    assert sealed == [False]


def test_busy_monitor_drops_duplicate_sample_without_holding_cleanup(monkeypatch):
    entered, release = Event(), Event()
    guard = Lock()
    calls = []

    def slow(n):
        calls.append((n, current_thread().daemon))
        entered.set()
        release.wait(5)

    monkeypatch.setattr(pc, "_observing", guard)
    monkeypatch.setattr(pc, "observe", slow)
    try:
        pc.observe_async(1)
        assert entered.wait(2)
        pc.observe_async(2)
        assert calls == [(1, True)]
        assert guard.locked()
    finally:
        release.set()
    assert guard.acquire(timeout=2)
    guard.release()
