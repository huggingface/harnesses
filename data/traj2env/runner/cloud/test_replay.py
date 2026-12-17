"""Verify independent case execution and fail-closed replay aggregation."""

import threading

import pytest

from cloud import replay

EID = "queue--ts-aa"
CASES = [*replay.PROBES, *replay.run_ids(EID)]


def _results():
    return {
        case: {key: [] if key == "failures" else case for key in replay.KEYS}
        for case in CASES
    }


def test_two_workers_isolate_inputs_and_keep_order(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test.sh").write_text("protected")
    for path in filter(None, replay.PROBES.values()):
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(path)
    barrier = threading.Barrier(2, timeout=10)
    roots = {}
    expected = _results()

    def trial(tag, root, command, verify, artifacts, mounts):
        roots[tag] = root
        if tag in CASES[:2]:
            barrier.wait()
        assert (root / "tests" / "test.sh").read_text() == "protected"
        script = root / "solution/check.sh"
        if tag in replay.PROBES:
            assert not mounts
            assert script.exists() == bool(replay.PROBES[tag])
            if script.exists():
                assert script.read_text() == replay.PROBES[tag]
        else:
            assert not script.exists()
            assert mounts == {root / "changes": "/changes:ro"}
            assert (root / "changes/app/source.py").read_text() == tag
        return 0, tag

    def execute(case):
        edits = None if case in replay.PROBES else {"app/source.py": case}
        return replay.run_case(tmp_path, case, [], case, edits)

    monkeypatch.setattr(replay, "run_separate_trial", trial)
    monkeypatch.setattr(replay, "names", lambda _: [])
    monkeypatch.setattr(replay, "_grade_report", lambda tag, *a, **k: expected[tag])
    monkeypatch.setenv("REPLAY_CASE_WORKERS", "2")
    observed = replay._checked_cases(EID, expected, execute)
    assert list(observed) == CASES and observed == expected
    assert len(set(roots.values())) == 11
    assert not any(path.exists() for path in roots.values())


def test_default_serial_and_mismatch_prevents_receipt(monkeypatch):
    expected = _results()
    monkeypatch.delenv("REPLAY_CASE_WORKERS", raising=False)
    caller = threading.get_ident()

    def serial(case):
        assert threading.get_ident() == caller
        return expected[case]

    assert replay._checked_cases(EID, expected, serial) == expected
    bad = _results()
    bad[CASES[-1]]["failures"] = ["unexpected"]
    monkeypatch.setenv("REPLAY_CASE_WORKERS", "2")
    with pytest.raises(ValueError, match="differs on .*failures"):
        replay._checked_cases(EID, expected, bad.__getitem__)
    monkeypatch.setenv("REPLAY_CASE_WORKERS", "3")
    with pytest.raises(ValueError, match="REPLAY_CASE_WORKERS"):
        replay._checked_cases(EID, expected, serial)
