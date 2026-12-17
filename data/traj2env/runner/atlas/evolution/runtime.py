"""Offline Tasksmith backend and the shared Atlas project-action interface."""

from __future__ import annotations

import ast
import re
import shutil
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

from harbor.models.task.task import Task
from repo2rlenv.pipelines.trajectory.docker import run_separate_trial
from tasksmith.gate import NORMALIZED_MTIME_EPOCH
from tasksmith.models import ControlTrialReceipt
from tasksmith.seed import compute_bundle_sha256

from ..episode import Starter, checked_name
from ..execution import Execution, _subprocess
from ..spec import digest, read, save
from .author import PROTECTED, PUBLIC, files
from .plan import BUNDLES, IMAGE, RECORDS, VM_CONFIG, VM_TAG

PUBLIC_CMD = "python -m pytest -v --no-header --tb=no -rN -p no:cacheprovider " + PUBLIC

VERIFY = r"""
set -euo pipefail
cd /workspace
chmod -R a+rX,go-w /workspace /tests
find /workspace /tests -exec touch -d @1767225600 {} +
mkdir -p /logs/verifier
chown 65534:65534 /logs/verifier
HOME=/tmp timeout 150 setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs bash /tests/test.sh > /tmp/output 2>&1 || { tail -c 1200 /tmp/output; exit 55; }
test -s /logs/verifier/junit.xml || { tail -c 1200 /tmp/output; exit 56; }
printf 'ATLAS_REWARD='
cat /logs/verifier/reward.txt
printf '\nATLAS_JUNIT_START\n'
head -c 4194304 /logs/verifier/junit.xml
printf '\nATLAS_JUNIT_END\n'
"""


def assert_image():
    got = _subprocess(
        ["docker", "image", "inspect", VM_TAG, "--format", "{{.Id}}"],
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    ).stdout.strip()
    if got != VM_CONFIG:
        raise RuntimeError("Unexpected offline image " + got)
    assert NORMALIZED_MTIME_EPOCH == 1767225600


def names(task):
    tree = ast.parse((task / PROTECTED).read_text())
    ids = [
        n.name
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    ]
    assert len(ids) >= 10 and len(ids) == len(set(ids))
    return ids


def starter(task):
    ws = files(task / "environment")
    edits = frozenset(k for k in ws if k.startswith("app/") and k.endswith(".py"))
    return Starter(
        (task / "instruction.md").read_text(),
        "/workspace",
        PUBLIC_CMD,
        ws,
        frozenset(ws.keys() - edits),
        edits,
    )


def _grade_report(stdout, expected, *, solver):
    m = re.search(
        r"ATLAS_REWARD=(-?[0-9]+)\s+ATLAS_JUNIT_START\n(.*?)\nATLAS_JUNIT_END",
        stdout,
        re.DOTALL,
    )
    if not m:
        raise RuntimeError("Missing grade or malformed XML boundary")
    code = int(m.group(1))
    root = ET.fromstring(m.group(2))
    cases = list(root.iter("testcase"))
    if not cases:
        raise RuntimeError("No cases in verifier output")
    if any(c.find("error") is not None for c in cases):
        msg = " ".join("".join(e.itertext()) for e in root.iter("error"))
        if (
            solver
            and code == -1
            and ("/workspace/app/" in msg or "app/" in msg or "from 'app" in msg)
        ):
            return {
                "reward": 0.0,
                "evaluation_status": "invalid_submission",
                "passed_tests": 0,
                "executed_tests": 0,
                "total_tests": len(expected),
                "failed_tests": 0,
                "failures": [],
                "diagnostic": msg[-900:],
                "test_names": expected,
            }
        raise RuntimeError("Collection failed in verifier: " + msg[-500:])
    found = [x.get("name") for x in cases]
    if sorted(found) != sorted(expected) or any(
        x.find("skipped") is not None for x in cases
    ):
        raise RuntimeError(
            f"Verifier test identity differs ({len(found)} vs {len(expected)})"
        )
    failed = {
        c.get("name"): c.find("failure").get("message", "")[:300]
        for c in cases
        if c.find("failure") is not None
    }
    if code != int(not failed):
        raise RuntimeError("Test cases and verifier status disagree")
    return {
        "reward": float(code),
        "evaluation_status": "graded",
        "passed_tests": len(expected) - len(failed),
        "executed_tests": len(expected),
        "total_tests": len(expected),
        "failed_tests": len(failed),
        "failures": list(failed),
        "test_names": expected,
        "diagnostic": "\n".join(n + " " + v for n, v in failed.items())[:1200],
    }


def verify(task, *, script=None, submission=None):
    config = tomllib.loads((task / "task.toml").read_text())
    if (
        config["verifier"]["environment_mode"] != "separate"
        or config["environment"]["docker_image"] != IMAGE
        or [a["source"] for a in config["artifacts"]] != ["/workspace"]
    ):
        raise ValueError("Different verification boundary")
    assert not (script and submission)
    t = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="atlas-evo-") as name:
        root = Path(name)
        temp = root / "lab"
        (temp / "solution").mkdir(parents=True)
        shutil.copytree(task / "tests", temp / "tests")
        project = root / "files"
        project.mkdir()
        for path, data in (
            submission if submission is not None else files(task / "environment")
        ).items():
            dst = project / checked_name(path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data.encode())
        cmd = "set -euo pipefail\ncd /workspace\ncp -a /submitted/. .\n"
        if script:
            shutil.copyfile(script, temp / "solution/candidate.sh")
            cmd += "bash /solution/candidate.sh\n"
        rc, output = run_separate_trial(
            VM_TAG, temp, cmd, VERIFY, config["artifacts"], {project: "/submitted:ro"}
        )
    if rc:
        raise RuntimeError(
            "Separate verifier exited " + str(rc) + ": " + output[-1100:]
        )
    return dict(
        _grade_report(output, names(task), solver=submission is not None),
        elapsed_s=round(time.monotonic() - t, 3),
        image_config=VM_CONFIG,
    )


class Backend:
    def __init__(self):
        self.details = {}

    def run_separate_verifier_trial(
        self, bundle_dir, *, control_name, agent_script_path, expected_reward
    ):
        r = verify(bundle_dir, script=agent_script_path)
        self.details[control_name] = r
        behavior = True
        if control_name == "known_wrong_probe":
            stage = len(bundle_dir.name.split("--ts-")[1])
            behavior = (
                0 < r["failed_tests"] < r["total_tests"]
                and all(x.startswith(f"test_s{stage}_") for x in r["failures"])
                and (
                    "assert" in r["diagnostic"].lower()
                    or "expected" in r["diagnostic"].lower()
                )
            )
        elif control_name == "noop":
            behavior = 0 < r["failed_tests"] < r["total_tests"]
        print(
            bundle_dir.name,
            control_name,
            r["passed_tests"],
            "/",
            r["total_tests"],
            "expected",
            expected_reward,
            "behavior",
            behavior,
            flush=True,
        )
        return ControlTrialReceipt(
            control_name=control_name,
            expected_reward=expected_reward,
            actual_reward=int(r["reward"]),
            passed=(r["reward"] == expected_reward and behavior),
            executed_tests=r["executed_tests"],
            failed_tests=r["failed_tests"],
            behavioral_failure_verified=behavior,
            wall_sec=r["elapsed_s"],
            diagnostic=r["diagnostic"],
        )


class ChildExecution(Execution):
    def __init__(self, eid, folder):
        self.task = BUNDLES / eid
        self.eid = eid
        self.folder = folder
        self.results = []
        self.record = read(RECORDS / (eid + ".json"))
        check_receipt(self.task, self.record)
        self.starter = starter(self.task)
        self.harbor = Task(self.task)
        self.image = VM_TAG
        assert self.starter.fingerprint == self.record["fingerprint"]

    def grade(self, files):
        self.check_files(files)
        r = verify(self.task, submission=files)
        save(
            self.folder / "verifier.json",
            {
                **r,
                "environment": self.eid,
                "project_sha256": digest(files),
                "starter_sha256": self.starter.fingerprint,
            },
        )
        return r["reward"]


def check_receipt(task, record):
    gate = record["gate"]
    assert (
        gate["all_controls_passed"]
        and not gate["static_issues"]
        and gate["partition_report"]["passed"]
    )
    assert gate["task_id"] == task.name and gate[
        "bundle_sha256"
    ] == compute_bundle_sha256(task)
    assert all(
        record["metadata"][k]
        for k in ("solution_first_observed", "solution_idempotent")
    )
    assert (
        gate["parity_verdict"]["passed"]
        and gate["parity_verdict"]["distinct_family_verified"]
    )
    assert (
        set(gate["controls"])
        == set(record["details"])
        == {"noop", "oracle", "replay", "known_wrong_probe", "valid_alt_probe"}
    )
    for key, c in gate["controls"].items():
        expected = int(key not in {"noop", "known_wrong_probe"})
        assert c["expected_reward"] == c["actual_reward"] == expected and c["passed"]
        assert (
            c["executed_tests"] == len(names(task)) and c["behavioral_failure_verified"]
        )
        assert c["separate_verifier"] and c["egress_blocked"]
        assert record["details"][key]["reward"] == expected
    assert starter(task).fingerprint == record["fingerprint"]
