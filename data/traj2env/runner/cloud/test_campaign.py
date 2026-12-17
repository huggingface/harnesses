"""Offline qualification for the HF Jobs orchestration code."""

from types import SimpleNamespace

import pytest

from atlas.evolution import journal, recover, rounds
from atlas.meter import reserve, settle, transaction
from atlas.spec import CELLS


def test_six_cells_in_three_guests(monkeypatch):
    commands = []

    def launch(cmd, cwd, env, check):
        commands.append(cmd)
        assert env["HF_TOKEN"] == "dummy"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rounds.subprocess, "run", launch)
    monkeypatch.setenv("ATLAS_SHARDS", "3")
    monkeypatch.setenv("HF_TOKEN", "dummy")
    assert rounds.child_process("queue--ts-a", build=False, workers=6) == 0
    assert {cmd[4] for cmd in commands} == {
        "vm/tmp/docker.env",
        "vm/tmp/third/docker.env",
        "vm/tmp/fourth/docker.env",
    }
    assert len(commands) == 3
    assert sorted(
        x for cmd in commands for x in cmd[cmd.index("--only") + 1 :]
    ) == sorted(CELLS)


def test_control_guest_is_separate(monkeypatch):
    def launch(cmd, cwd, env, check):
        assert cmd[4] == "vm/tmp/second/docker.env"
        assert not {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} & env.keys()
        assert "--only" not in cmd
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(rounds.subprocess, "run", launch)
    monkeypatch.setenv("ATLAS_SHARDS", "3")
    monkeypatch.setenv("HF_TOKEN", "dummy")
    assert rounds.child_process("queue--ts-b", build=True, workers=6) == 1


def test_per_task_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "DURABLE", tmp_path)
    db = tmp_path / "test.sqlite"
    for eid in ["queue--ts-aa", "telemetry--ts-ba"]:
        for cell, (_, model) in CELLS.items():
            provider = {
                "provider": "deepinfra",
                "pricing": {"input": 0.1, "output": 0.2},
                "context_length": 100000,
            }
            cid = reserve(eid + "--by--" + cell, model, provider, 300, db=db)
            with transaction(db) as con:
                journal.record(con, cid)
            settle(cid, "200", {"prompt_tokens": 2, "completion_tokens": 1}, db=db)
            with transaction(db) as con:
                journal.record(con, cid)
        path = tmp_path / "requests" / (eid + ".jsonl")
        records = recover.provider_records(path)
        assert len(records) == 6
        assert all(
            r["run"].startswith(eid + "--by--") and r["status"] == "200"
            for r in records.values()
        )
        with path.open("ab") as out:
            out.write(path.read_bytes().splitlines()[-1] + b"\n")
        with pytest.raises(AssertionError):
            recover.provider_records(path)


def test_recover_only_unstarted_cells(tmp_path, monkeypatch):
    eid = "queue--ts-ab"
    rows = {
        r: dict(id=r, cell=r.split("--by--")[-1], status="done", reward=1)
        for r in rounds.run_ids(eid)
    }
    for cell in ("pi-glm", "opencode-glm"):
        rid = eid + "--by--" + cell
        rows[rid] = dict(
            id=rid,
            cell=cell,
            status="failed",
            reason="TimeoutExpired",
            requests=0,
            cost_usd=0,
            reserved_usd=0,
            attempt=1,
            prompt_tokens=0,
            completion_tokens=0,
        )
    monkeypatch.setattr(rounds, "TRIALS", tmp_path)
    monkeypatch.setattr(rounds, "trial", rows.__getitem__)
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return 0

    monkeypatch.setattr(rounds, "child_process", record)
    assert rounds.recover_startup(eid) == 0
    assert calls == [
        (
            (eid,),
            dict(
                build=False,
                workers=1,
                retry=True,
                shard=("vm/tmp", ["pi-glm", "opencode-glm"]),
            ),
        )
    ]
    ex = rows[eid + "--by--pi-glm"]
    for change in [
        dict(attempt=2),
        dict(status="done"),
        dict(requests=1),
        dict(reserved_usd=0.01),
        dict(cost_usd=0.01),
        dict(reward=0),
        dict(reason="ConnectError"),
        dict(prompt_tokens=5),
    ]:
        assert not rounds.startup_timeouts([{**ex, **change}])
    for name in (
        "checks.json",
        "harness.json",
        "trajectory.json",
        "active-trajectory.json",
        "incomplete.json",
        "verifier.json",
    ):
        path = tmp_path / ex["id"] / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
        assert not rounds.startup_timeouts([ex])
        path.unlink()
