"""Cross-check paired and weighted statistics and the portable Harbor archive."""

import csv
import io
import json
import zipfile
from copy import deepcopy

import pytest

from atlas.audit import verify_controls
from atlas.exports import csv_file, downloads, pack_tasks, results
from atlas.publish import check_bytes
from atlas.spec import digest, plan


def test_weighting_matches_complete_groups_only():
    design = plan()
    envs = design["environments"][:3]
    for e, fp in zip(envs, ["a", "a", "b"], strict=True):
        e.update(status="done", fingerprint=fp)
    for t in design["evaluation"]:
        if t["env"] in (envs[0]["id"], envs[1]["id"]):
            t.update(status="done", tool_calls=10, reward=1)
        elif t["env"] == envs[2]["id"] and t["cell"] == "pi-qwen":
            t.update(status="done", tool_calls=11, reward=0)
    _, summary = results(design)
    row = next(
        r for r in summary if r["stage"] == "evaluation" and r["cell"] == "pi-qwen"
    )
    assert row["passed"] == 2 and row["graded"] == 3
    assert row["raw_pass_rate"] == pytest.approx(2 / 3)
    assert row["starter_weighted_pass_rate"] == 0.5
    assert row["fully_paired_environments"] == 2
    assert row["paired_starter_weighted_pass_rate"] == 1
    counts = {
        "generation.csv": 42,
        "evaluation.csv": 294,
        "environments.csv": 49,
        "scores.csv": 12,
    }
    for key, f in downloads(design).items():
        assert len(list(csv.DictReader(io.StringIO(f.decode())))) == counts[key]


def test_task_package():
    eid = "abc"
    d = {
        "environments": [
            {
                "id": eid,
                "status": "pending",
                "provenance": "agent_repair",
                "fingerprint": "xyz",
            }
        ]
    }
    with pytest.raises(ValueError):
        pack_tasks(d, {})
    d["environments"][0]["status"] = "done"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("task.toml", "ok")
        z.writestr("tests/test.sh", "test")
    files = {"atlas/tasks/abc.zip": buf.getvalue(), "atlas/controls/abc.json": b"{}"}
    raw = pack_tasks(d, files)
    assert raw == pack_tasks(d, files)
    with zipfile.ZipFile(io.BytesIO(raw)) as package:
        manifest = json.loads(package.read("manifest.json"))
        item = manifest["tasks"][0]
        assert item["files"]["task.toml"] == digest(package.read("tasks/abc/task.toml"))
        assert item["controls_sha256"] == digest(package.read("controls/abc.json"))
        assert (package.getinfo("tasks/abc/tests/test.sh").external_attr >> 16) & 0o111


def test_bad_control_and_credential_block_publication():
    names = ["original_fix", "original_fix_again", "do_nothing", "tamper_with_check"]
    record = {
        "gate": "clean",
        "controls": [
            {
                "name": label,
                "expected": expected,
                "exit_code": 0,
                "reward": str(expected),
            }
            for label, expected in zip(names, [1, 1, 0, 0], strict=True)
        ],
    }
    verify_controls(record)
    for field, value in [("expected", 1), ("exit_code", 1), ("reward", 1)]:
        bad = deepcopy(record)
        bad["controls"][3][field] = value
        with pytest.raises(ValueError):
            verify_controls(bad)
    with pytest.raises(ValueError):
        check_bytes(b"hf_" + b"A" * 24)
    text = csv_file(["name"], [{"name": "  =1+1"}])
    assert next(iter(csv.DictReader(io.StringIO(text.decode()))))["name"].startswith(
        "'"
    )


def test_tool_counts_exclude_snapshots_and_reference_edits():
    from atlas.episode import ProjectAction
    from atlas.exports import tool_stats

    from .test_episode import EDIT, episode

    env = episode()
    env.reset()
    env.step(ProjectAction(op="edit"))
    env.step(ProjectAction(op="write", path="tests/test_math.py", content="bad"))
    env.step(EDIT)
    env.finish("model_turn_limit")
    trace = env.atif()
    trace["steps"].append(
        {
            "extra": {"origin": "reference_completion"},
            "tool_calls": [{"function_name": "Write"}],
        }
    )
    assert tool_stats(trace) == {
        "missing_paths": 1,
        "rejected_actions": 2,
        "source_writes": 1,
    }
