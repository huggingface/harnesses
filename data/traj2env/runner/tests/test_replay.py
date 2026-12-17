import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from atlas.episode import ProjectAction
from atlas.recover import ending, exact_files, restore, terminal_case
from atlas.spec import digest, plan

from .test_episode import EDIT, GOOD, START, episode, grade, public_check


def test_plan_complete_no_collisions():
    design = plan()
    assert len(design["cells"]) == 6
    assert len(design["seeds"]) == 7
    for stage, n in [("generation", 42), ("environments", 49), ("evaluation", 294)]:
        assert len(design[stage]) == n == len({r["id"] for r in design[stage]})
    for e in design["environments"]:
        cells = {r["cell"] for r in design["evaluation"] if r["env"] == e["id"]}
        assert cells == {c["id"] for c in design["cells"]}


def test_resume_without_a_new_model_call():
    env = episode()
    env.reset()
    env.step(ProjectAction(op="edit", content="missing a path"))
    env.step(EDIT)
    trace = env.atif()
    assert exact_files(trace, START) == env.files
    rebuilt = restore(
        trace, SimpleNamespace(starter=START, check=public_check, grade=grade)
    )
    assert rebuilt.state.step_count == 2
    assert rebuilt.files["api.py"] == GOOD
    rebuilt.finish("opencode_repeat_guard")
    assert rebuilt.reward == 1
    assert ending(rebuilt.atif(), None) == "opencode_repeat_guard"
    assert digest(rebuilt.atif()["steps"][: len(trace["steps"])]) == digest(
        trace["steps"]
    )
    changed = deepcopy(trace)
    changed["extra"]["starter_sha256"] = "bad"
    with pytest.raises(ValueError, match="Wrong starter"):
        exact_files(changed, START)
    changed = deepcopy(trace)
    changed["steps"][-1]["tool_calls"][0]["arguments"]["file_path"] = (
        "tests/test_math.py"
    )
    with pytest.raises(ValueError, match="Non-source"):
        exact_files(changed, START)


def test_limit_cannot_masquerade_as_submit():
    env = episode(max_steps=1)
    env.reset()
    env.step(ProjectAction(op="list"))
    assert env.done and env.reward == 0
    assert ending(env.atif(), "submitted") == "step_limit"


def test_only_confirmed_repeat_guard_qualifies_for_recovery(tmp_path):
    meta = {"error": "harness error event", "tool_calls": 5, "proxy_errors": []}
    assert terminal_case(tmp_path, meta) is None
    (tmp_path / "native").mkdir()
    path = tmp_path / "native/harness.jsonl"

    def event(msg):
        return json.dumps({"type": "error", "error": {"data": {"message": msg}}}) + "\n"

    path.write_text(
        event(
            'The rule prevents you from using this specific tool call. [{"permission":"doom_loop"}]'
        )
    )
    assert terminal_case(tmp_path, meta) == "opencode_repeat_guard"
    assert terminal_case(tmp_path, dict(meta, proxy_errors=["ReadTimeout"])) is None
    path.write_text(event("Unrelated error"))
    assert terminal_case(tmp_path, meta) is None
