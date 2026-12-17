"""Control-plane tests only. No model calls, daemon, or paid work."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from cloud import guest_pool as pool


@pytest.mark.parametrize("target", [1, 6, 12, 18, 24, 36])
def test_balanced_slots(target):
    guests = [f"vm/tmp/solver{i:02}" for i in range(1, 13)]
    result = pool.distribute(guests, target)
    assert len(result) == min(target, len(guests))
    assert len(dict(result)) == len(result)
    counts = [n for _, n in result]
    assert sum(counts) == target
    assert 1 <= min(counts) <= max(counts) <= 3
    assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("guests,n", [([], 1), (["vm"], 0), (["vm"], 4), (["vm", "vm"], 2)])
def test_bad_slots(guests, n):
    with pytest.raises(ValueError):
        pool.distribute(guests, n)


def test_failed_guest_is_not_ready(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    Path("vm/tmp").mkdir(parents=True)
    monkeypatch.setenv("ATLAS_SOLVER_VMS", "2")
    monkeypatch.setenv("ATLAS_CONTROL_VMS", "1")
    monkeypatch.setattr(pool, "_ports", lambda count: list(range(23000, 23000+count)))
    monkeypatch.setattr(pool.subprocess, "run", lambda *a, **k: None)

    def fake(guest, slots, port):
        if guest.endswith("solver02"):
            return {"guest": guest, "slots": slots, "failure": {"daemon_live": False}}
        return {"guest": guest, "slots": slots, "public_seconds": [1.0]*slots}

    monkeypatch.setattr(pool, "_trial", fake)
    pool.boot()
    lines = (pool.POOL / "pool.env").read_text().splitlines()
    assert lines == [
        "export ATLAS_SOLVER_GUESTS='vm/tmp/solver01'",
        "export ATLAS_CONTROL_GUESTS='vm/tmp/control01'",
    ]
    monkeypatch.setattr(pool, "_wave", lambda *a, **k: ["vm/tmp/solver01"])
    with pytest.raises(RuntimeError, match="No control guests"):
        pool.boot()


def test_health_uses_only_guest_and_no_credentials(monkeypatch):
    calls = []

    def docker(command, **kwargs):
        calls.append(command)
        env = kwargs["env"]
        assert not {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "DOCKER_HOST"}.intersection(env)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(returncode=0, stdout=b"client")

    monkeypatch.setenv("HF_TOKEN", "fake")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "fake")
    monkeypatch.setenv("DOCKER_HOST", "fake")
    monkeypatch.setattr(pool.subprocess, "run", docker)
    for guest in ("", "vm/tmp", "/tmp/solver01", "vm/tmp/../solver02"):
        assert not pool.healthy(guest)
    assert not calls
    assert not pool.healthy("vm/tmp/solver02")
    assert pool.healthy("vm/tmp/control01")
    assert [c[-1] for c in calls] == ["vm/tmp/solver02", "vm/tmp/control01"]
