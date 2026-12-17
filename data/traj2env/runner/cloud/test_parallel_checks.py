"""Read-only concurrency tests independent of real registry or scanner access."""

import importlib.util
import sys
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from atlas.evolution import audit
from atlas.spec import digest, save


@pytest.fixture
def rows(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "TRIALS", tmp_path)
    items = []
    for i in range(13):
        rid = f"trial-{i}"
        trace = {"session_id": rid}
        save(tmp_path / rid / "trajectory.json", trace)
        items.append({"id": rid, "trace_sha256": digest(trace)})
    return items


def test_parallel_trace_coverage(rows, monkeypatch):
    calls = []
    ready = threading.Barrier(6, timeout=15)

    def scan(path):
        rid = path.parent.name
        calls.append((rid, threading.get_ident()))
        if int(rid.split("-")[1]) < 6:
            ready.wait()
        return True, "clean"

    monkeypatch.setattr(audit, "scan_trajectory", scan)
    assert audit._scan_all(rows) == len(rows)
    assert Counter(rid for rid, _ in calls) == Counter(r["id"] for r in rows)
    assert len({worker for _, worker in calls}) == 6


@pytest.mark.parametrize("bad", [(True, "skipped"), (False, "blocked"), (False, "scan error")])
def test_one_bad_scan_blocks_publication(rows, monkeypatch, bad):
    def scan(path):
        return bad if path.parent.name == "trial-7" else (True, "clean")

    monkeypatch.setattr(audit, "scan_trajectory", scan)
    with pytest.raises(ValueError, match="trial-7"):
        audit._scan_all(rows)


def test_trace_cannot_change_mid_scan(rows, monkeypatch):
    def scan(path):
        save(path, {"session_id": "changed"})
        return True, "clean"

    monkeypatch.setattr(audit, "scan_trajectory", scan)
    with pytest.raises(AssertionError):
        audit._scan_all(rows[:1])


def test_duplicate_or_missing_trace(rows, monkeypatch):
    monkeypatch.setattr(audit, "scan_trajectory", lambda _: (True, "clean"))
    with pytest.raises(AssertionError):
        audit._scan_all([rows[1], rows[1]])
    (audit.TRIALS / rows[2]["id"] / "trajectory.json").unlink()
    with pytest.raises(FileNotFoundError):
        audit._scan_all(rows)


def test_parallel_registry_results_stay_with_their_images():
    # The actual build runs in a separate OpenEnv 1.0.0 environment. Only
    # substitute those imports, then exercise the production mapping code.
    path = Path(__file__).with_name("portable.py")
    spec = importlib.util.spec_from_file_location("portable_check", path)
    portable = importlib.util.module_from_spec(spec)
    deps = {
        "openenv.harbor.images": SimpleNamespace(OCIRegistryClient=None, parse_image_ref=None),
        "pull_image": SimpleNamespace(CONFIG=None, IMAGE="private@sha256:example"),
    }
    with patch.dict(sys.modules, deps):
        spec.loader.exec_module(portable)
    inputs = {str(i): (f"pin{i}", {"workspace": i}) for i in range(13)}
    results = {key: {"image": pin, "files": data} for key, (pin, data) in inputs.items()}

    def verify(client, base, config, pin, expected):
        if client == "fail" and pin == "pin7":
            raise ValueError("unverified image")
        return {"image": pin, "files": expected}

    portable.verify = verify
    portable.write = Mock()
    assert portable._verify_all("pass", {}, {}, inputs) == results
    with pytest.raises(ValueError, match="unverified image"):
        portable._verify_all("fail", {}, {}, inputs)
    portable.write.assert_not_called()
    with patch.object(portable.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
        portable.cli("tasks", "--verify-only")
        assert run.call_args.args[0][-2:] == ["--concurrency", "6"]
