"""Episode tests never run code from an agent or the Atlas dataset."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from harbor.models.trajectories.trajectory import Trajectory as Harbor
from openenv.core.env_server import Environment
from pydantic import ValidationError
from repo2rlenv.pipelines.trajectory.families.repair import Repair, is_check_file
from repo2rlenv.pipelines.trajectory.gate import scan_trajectory
from repo2rlenv.pipelines.trajectory.trajectory import Trajectory

from atlas.episode import PYTEST_SETUP, Feedback, ProjectAction, RepairEnv, Starter

AGENT = {"name": "offline-fixture", "version": "1", "model_name": "fixture"}
START = Starter(
    "Return the difference.",
    "/workspace",
    "python -m pytest -v tests/test_math.py",
    {
        "api.py": "def delta(x,y):\n    return x + y\n",
        "tests/test_math.py": "assert delta(9,5) == 4\n",
        "README.md": "A\n\nB\n",
    },
    frozenset({"tests/test_math.py"}),
    frozenset({"api.py"}),
)
GOOD = START.files["api.py"].replace("x + y", "x - y")
EDIT = ProjectAction(op="edit", path="api.py", old="x + y", content="x - y")
FINISH = ProjectAction(op="submit")


def public_check(files):
    if files["api.py"] == GOOD:
        return 0, "tests/test_math.py::test_delta PASSED"
    return 1, "tests/test_math.py::test_delta FAILED"


def grade(files):
    return float(files["api.py"] == GOOD)


def episode(**kw):
    return RepairEnv(START, AGENT, public_check, grade, **kw)


def test_successful_trace_and_leak_boundary(tmp_path):
    e = episode()
    assert isinstance(e, Environment)
    with pytest.raises(RuntimeError):
        e.atif()
    with pytest.raises(RuntimeError):
        e.step(EDIT)
    feedback = e.reset(episode_id="synthetic-difference")
    assert isinstance(feedback, Feedback)
    assert START.prompt in feedback.output
    assert "FAILED" in feedback.output and GOOD not in feedback.output
    assert e.state.step_count == 0 and not e.done
    assert e.step(ProjectAction(op="list")).output == "\n".join(sorted(START.files))
    assert (
        e.step(ProjectAction(op="read", path="/workspace/api.py")).output
        == START.files["api.py"]
    )
    assert e.step(EDIT).ok
    assert e.step(ProjectAction(op="test")).ok
    result = e.step(FINISH)
    assert result.reward == 1.0 and result.done and result.ok
    assert e.reward == 1.0 and e.done
    assert e.state.step_count == 5 and e.state.episode_id == "synthetic-difference"
    with pytest.raises(RuntimeError):
        e.step(FINISH)
    data = e.atif()
    assert "reward" not in json.dumps(data)
    assert data["schema_version"] == "ATIF-v1.7"
    Harbor.model_validate(data)
    assert all(step["tool_calls"][0]["arguments"] for step in data["steps"][1:])
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(data))
    assert scan_trajectory(path) == (True, "clean")
    setup = data["steps"][1]
    assert setup["extra"]["command_executed"] is False
    assert setup["observation"]["results"][0]["content"] == ""
    assert setup["llm_call_count"] == 0
    for step in data["steps"][1:]:
        if step["extra"]["origin"] == "environment_snapshot":
            assert step["observation"]["results"][0]["content"].startswith("1\t")
            assert step["llm_call_count"] == 0
    trace = Trajectory(data)
    runs, fs = trace.replay()
    assert [r.exit_code for r in runs] == [0, 1, 0, 0]
    assert runs[0].command == PYTEST_SETUP
    assert data["steps"][-1]["extra"]["origin"] == "submission_check"
    assert fs.files["/workspace/api.py"] == GOOD
    assert not fs.lost_files
    (c,) = Repair().find_candidates(trace)
    assert c.setup_commands == [(PYTEST_SETUP, START.root)]
    assert c.files_at_failure == START.files
    assert c.files_at_success == e.files
    assert c.changed_files == ["api.py"]
    e.reset(episode_id="second")
    assert e.files == START.files and not e.done and e.reward is None
    assert e.state.step_count == 0 and e.state.episode_id == "second"
    assert not e.final_output


def test_file_integrity_and_rejected_actions():
    e = episode()
    e.reset()
    for path in (
        "../api.py",
        "/etc/passwd",
        "/workspace/../api.py",
        "/workspace/.git/config",
        "//workspace/api.py",
        "api.py/..",
        "unknown.py",
        "",
        "a\x00b",
        r"a\..\b",
    ):
        assert not e.step(ProjectAction(op="read", path=path)).ok
        assert not e.step(ProjectAction(op="write", path=path, content="x")).ok
    for path in ("README.md", "tests/test_math.py"):
        assert e.step(ProjectAction(op="read", path=path)).ok
        assert not e.step(ProjectAction(op="write", path=path, content="")).ok
    for action in (
        ProjectAction(op="edit", path="api.py", old="never matched", content=""),
        ProjectAction(op="edit", path="api.py", old="x", content="bad"),
        ProjectAction(op="edit", path="api.py", old="", content="bad"),
        ProjectAction(op="write", path="api.py"),
        ProjectAction(op="write", path="api.py", content="\x00"),
        ProjectAction(op="write", path="api.py", content="a" * (256 * 1024 + 1)),
    ):
        assert not e.step(action).ok
    assert e.files == START.files
    assert e.step(FINISH).reward == 0
    trace = Trajectory(e.atif())
    assert not Repair().find_candidates(trace)
    runs, fs = trace.replay()
    assert runs[1].files_before == runs[-1].files_before == fs.files
    with pytest.raises(ValidationError):
        ProjectAction(op="shell", content="forbidden")
    with pytest.raises(ValidationError):
        ProjectAction(op="read", extra_field=42)


def test_last_failure_and_extended_text_round_trip():
    starter = replace(
        START,
        files=START.files
        | {
            "README.md": "truncated is literal\n\t 42\r\n",
            "empty.py": "",
            "unicode.md": "λ ↓\n1\t 2\t hello\n\n",
        },
    )
    e = RepairEnv(starter, AGENT, public_check, grade)
    e.reset()
    assert e.step(ProjectAction(op="write", path="./api.py", content="aaa")).ok
    assert not e.step(ProjectAction(op="edit", path="api.py", old="aa", content="b")).ok
    assert e.files["api.py"] == "aaa"
    assert not e.step(ProjectAction(op="test")).ok
    assert e.step(ProjectAction(op="write", path="api.py", content=GOOD)).ok
    assert e.step(FINISH).reward == 1.0
    t = Trajectory(e.atif())
    runs, _ = t.replay()
    assert [r.exit_code for r in runs] == [0, 1, 1, 0]
    assert runs[1].files_before == {
        f"{starter.root}/{p}": text for p, text in starter.files.items()
    }
    (c,) = Repair().find_candidates(t)
    assert c.failing_run.step_id == runs[2].step_id
    assert c.files_at_failure == starter.files | {"api.py": "aaa"}
    assert c.files_at_success == e.files
    assert replace(starter, files=c.files_at_failure).fingerprint != starter.fingerprint


def test_identity_and_defensive_copies():
    other = replace(
        START, prompt="Another prompt", files=dict(reversed(list(START.files.items())))
    )
    assert other.fingerprint == START.fingerprint
    assert replace(START, command="pytest").fingerprint != START.fingerprint
    assert replace(START, root="/app").fingerprint != START.fingerprint
    assert replace(START, editable=frozenset()).fingerprint == START.fingerprint
    with pytest.raises(ValueError):
        replace(START, editable=START.protected)
    with pytest.raises(ValueError):
        replace(START, root="/x/../workspace")
    with pytest.raises(ValueError):
        replace(START, files=START.files | {"../outside": "x"})

    def mutate(files):
        files.clear()
        return 1, "test failure"

    e = RepairEnv(START, AGENT, mutate, grade)
    e.reset()
    e.files.clear()
    e.state.step_count = 100
    assert e.state.step_count == 0
    assert e.files == START.files
    x = e.atif()
    x["steps"].clear()
    assert e.atif()["steps"]


def test_budget_and_independent_grader():
    e = episode(max_steps=1)
    e.reset()
    final = e.step(EDIT)
    assert final.done and final.reward == 1.0
    assert e.atif()["steps"][-2]["extra"]["origin"] == "step_limit"
    e = RepairEnv(START, AGENT, public_check, lambda files: 0.0)
    e.reset()
    e.step(EDIT)
    assert e.step(FINISH).reward == 0.0
    assert "PASSED" in e.final_output
    e = RepairEnv(START, AGENT, public_check, lambda files: 0.25)
    e.reset()
    with pytest.raises(RuntimeError, match="binary"):
        e.step(FINISH)
    assert e.reward is None
    with pytest.raises(ValueError, match="already passes"):
        RepairEnv(START, AGENT, lambda files: (0, "passed"), grade).reset()
    with pytest.raises(RuntimeError, match="exit status"):
        RepairEnv(START, AGENT, lambda files: (125, "container failure"), grade).reset()


def test_automatic_harness_submission(tmp_path):
    e = episode()
    e.reset()
    assert e.step(EDIT).ok
    with pytest.raises(ValueError):
        e.finish(reason="arbitrary agent text")
    assert not e.done
    assert e.finish().reward == 1.0
    assert e.done and e.state.step_count == 1
    with pytest.raises(RuntimeError):
        e.finish()
    data = e.atif()
    dispatch = data["steps"][-2]
    assert dispatch["extra"]["origin"] == "harness_exit"
    assert dispatch["llm_call_count"] == 0
    assert data["steps"][-1]["extra"]["origin"] == "submission_check"
    path = tmp_path / "auto.json"
    path.write_text(json.dumps(data))
    assert scan_trajectory(path) == (True, "clean")


def file_digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def test_private_sources_if_present(tmp_path):
    """Replay reference edits only against the seven recorded observations."""
    paths = []
    for path in sorted(Path("private/inputs").glob("*.json")):
        data = json.loads(path.read_bytes())
        if isinstance(data, dict) and data.get("schema_version") == "ATIF-v1.7":
            paths.append(path)
    if not paths:
        pytest.skip("private source files unavailable")
    assert len(paths) == 7
    fingerprints = set()
    for n, path in enumerate(paths):
        source = Trajectory.load(path)
        (original,) = Repair().find_candidates(source)
        before = original.files_at_failure
        after = original.files_at_success
        protected = frozenset(p for p in before if is_check_file(p))
        editable = frozenset(
            p for p in before if p.endswith(".py") and p not in protected
        )
        starter = Starter(
            source.user_messages()[0][1],
            original.project_root,
            original.passing_run.command,
            before,
            protected,
            editable,
        )
        fingerprints.add(starter.fingerprint)

        def recorded_check(files, before=before, after=after, original=original):
            if file_digest(files) == file_digest(before):
                run = original.failing_run
            elif file_digest(files) == file_digest(after):
                run = original.passing_run
            else:
                raise AssertionError("No recorded observation for this snapshot")
            return run.exit_code, run.output

        e = RepairEnv(
            starter,
            AGENT,
            recorded_check,
            lambda f, after=after: float(file_digest(f) == file_digest(after)),
        )
        e.reset(episode_id=f"replay-fixture-{n}")
        for p in original.changed_files:
            response = e.step(ProjectAction(op="write", path=p, content=after[p]))
            assert response.ok
        assert e.step(FINISH).reward == 1.0
        data = e.atif()
        Harbor.model_validate(data)
        recorded = tmp_path / f"replay-{n}.json"
        recorded.write_text(json.dumps(data))
        try:
            passed, reason = scan_trajectory(recorded)
            assert passed and reason == "clean", reason
            (candidate,) = Repair().find_candidates(Trajectory.load(recorded))
            assert file_digest(candidate.files_at_failure) == file_digest(before)
            assert file_digest(candidate.files_at_success) == file_digest(after)
            assert candidate.setup_commands == original.setup_commands
            assert candidate.failing_run.exit_code == original.failing_run.exit_code
            assert candidate.passing_run.exit_code == original.passing_run.exit_code
        finally:
            recorded.unlink(missing_ok=True)
    assert len(fingerprints) == 7
