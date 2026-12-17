"""Rebuild ATIF repairs. Run the four stock Repo2RLEnv controls offline."""

from __future__ import annotations

import contextvars
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from harbor.models.task.task import Task
from harbor.models.trajectories.trajectory import Trajectory as ATIF
from repo2rlenv.pipelines.trajectory import docker, task
from repo2rlenv.pipelines.trajectory.families.repair import Repair, is_check_file
from repo2rlenv.pipelines.trajectory.gate import scan_trajectory
from repo2rlenv.pipelines.trajectory.pipeline import add_provenance
from repo2rlenv.pipelines.trajectory.task import Reject, make_tasks
from repo2rlenv.pipelines.trajectory.trajectory import Trajectory

from .episode import PYTEST_SETUP, Starter
from .spec import ENVS, RUNS, digest, now, read, save, source_path

OBS = contextvars.ContextVar("trial_observations", default=None)


def _observe(*args, **kwargs):
    response = docker.run_separate_trial(*args, **kwargs)
    observed = OBS.get()
    if observed is not None:
        rc, out = response
        obs = {
            "exit_code": rc,
            "reward": next(
                (s[7:] for s in reversed(out.splitlines()) if s.startswith("REWARD=")),
                None,
            ),
        }
        if rc or obs["reward"] is None or obs["reward"] == "":
            obs["diagnostic"] = out[-1200:]
        observed.append(obs)
    return response


def _offline_build(tag, context_dir):
    p = subprocess.run(
        [
            "docker",
            "buildx",
            "build",
            "--load",
            "--network=none",
            "--platform",
            "linux/amd64",
            "-q",
            "-t",
            tag,
            str(context_dir),
        ],
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    return None if p.returncode == 0 else p.stderr.strip()[-720:]


task.build_image = _offline_build
task.run_separate_trial = _observe
TEST = "python -m pytest -v --no-header --tb=no -rN -p no:cacheprovider "
ROOT_COMMANDS = {
    "/app": TEST + "test_app.py",
    "/workspace": TEST + "tests/test_outputs.py",
}


def problem(c, seed):
    prompt = Trajectory.load(source_path(seed)).user_messages()[0][1]
    editable = frozenset(
        p for p in c.files_at_failure if p.endswith(".py") and not is_check_file(p)
    )
    return Starter(
        prompt,
        c.project_root,
        c.passing_run.command,
        c.files_at_failure,
        frozenset(set(c.files_at_failure) - editable),
        editable,
    )


class OfflineRepair(Repair):
    def prepare(self, c):
        super().prepare(c)
        if (
            c.project_root not in ROOT_COMMANDS
            or c.cwd != c.project_root
            or c.passing_run.command != ROOT_COMMANDS[c.project_root]
        ):
            raise Reject("unrecognized_check")
        if c.setup_commands != [(PYTEST_SETUP, c.project_root)]:
            raise Reject("check_provisioning")
        if c.failing_run.lost_files or c.passing_run.lost_files:
            raise Reject("incomplete_files")
        if any(is_check_file(p) for p in c.changed_files):
            raise Reject("protected_file_change")
        if (
            re.fullmatch(
                r"\d{4}-\d{2}-\d{2}", c.trajectory.date_at(c.failing_run.step_id)
            )
            is None
        ):
            raise Reject("invalid_timestamp")

    def environment_files(self, c):
        files = super().environment_files(c)
        lines = files["Dockerfile"].splitlines()
        if lines[0] != "FROM python:3.12-bookworm":
            raise Reject("unexpected_base")
        lines[0] = "FROM atlas-offline-py:3.12"
        lines = [
            line
            for line in lines
            if not line.startswith(
                "RUN apt-get update && apt-get install -y --no-install-recommends "
            )
            and not (line.startswith("RUN mkdir -p ") and PYTEST_SETUP in line)
        ]
        files["Dockerfile"] = "\n".join(lines) + "\n"
        return files

    def check_in_image(self, c, image, scratch_dir):
        super().check_in_image(c, image, scratch_dir)
        self.counts = {
            "new_tests_passed": len(c.fail_to_pass),
            "preserved_tests": len(c.pass_to_pass),
            "fail_to_pass": c.fail_to_pass,
            "pass_to_pass": c.pass_to_pass,
        }


def source_for_env(eid):
    seed, who = eid.split("--")
    if who == "original":
        return source_path(seed)
    source = RUNS / eid / "trajectory.json"
    continuation = ENVS / eid / "continuation.json"
    if continuation.is_file():
        meta = read(continuation)["extra"]
        trial = read(RUNS / eid / "record.json")
        if trial["reward"] != 0 or meta.get("agent_prefix_sha256") != digest(
            read(source)
        ):
            raise ValueError("Continuation does not match the failed agent run")
        return continuation
    return source


def candidates(path):
    t = Trajectory.load(path)
    return t, Repair().find_candidates(t)


def starter_for(eid):
    _, choices = candidates(source_for_env(eid))
    if len(choices) != 1:
        raise ValueError("Expected exactly one repair per environment")
    return problem(choices[0], eid.split("--")[0])


def convert(eid, preview=False):
    seed, who = eid.split("--")
    path = source_for_env(eid)
    out = ENVS / eid
    record_file = out / "record.json"
    source_hash = digest(path.read_bytes())
    if record_file.exists():
        prev = read(record_file)
        if prev.get("source_sha256") != source_hash:
            raise ValueError("Source content changed for " + eid)
        if prev["status"] == "done":
            Task(out / "task")
            return prev
    origin = (
        "original"
        if who == "original"
        else "reference_continuation"
        if path.name == "continuation.json"
        else "agent_repair"
    )
    r = {
        "id": eid,
        "status": "running",
        "source_sha256": source_hash,
        "started_at": now(),
        "controls": [],
        "provenance": origin,
    }
    if who != "original":
        trial = read(RUNS / eid / "record.json")
        r.update(
            generation_sha256=trial["trace_sha256"], generation_reward=trial["reward"]
        )
    if origin == "reference_continuation":
        r.update(
            reference_sha256=digest(source_path(seed).read_bytes()),
            direct_rejection="no_repair",
        )
    save(record_file, r)

    def finish(status, reason, **extra):
        r.update(status=status, reason=reason, completed_at=now(), **extra)
        save(record_file, r)
        return r

    ATIF.model_validate(read(path))
    passed, gate = scan_trajectory(path)
    r["gate"] = gate
    if not passed or gate != "clean":
        return finish("skipped", "trajectory_gate")
    t, choices = candidates(path)
    if len(choices) != 1:
        return finish(
            "skipped",
            "no_repair" if not choices else "multiple_repairs",
            count=len(choices),
        )
    c = choices[0]
    spec = problem(c, seed)
    if not set(c.changed_files) <= spec.editable:
        return finish("skipped", "non_source_change")
    fam = OfflineRepair()
    r.update(
        fingerprint=spec.fingerprint,
        image=fam.image_tag(c),
        task_id=fam.task_id(c),
        first_step=c.failing_run.step_id,
        last_step=c.passing_run.step_id,
        changed_files=c.changed_files,
    )
    save(record_file, r)
    observations = []
    ctx = OBS.set(observations)
    try:
        with tempfile.TemporaryDirectory(prefix="convert-") as tmp:
            root = Path(tmp)
            started = time.monotonic()
            (rec,) = make_tasks(fam, t, root, set(), propose_only=preview)
            r["elapsed_s"] = round(time.monotonic() - started, 2)
            r["controls"] = [
                dict(name=n, expected=ex, **item)
                for (n, ex), item in zip(
                    [
                        ("original_fix", 1),
                        ("original_fix_again", 1),
                        ("do_nothing", 0),
                        ("tamper_with_check", 0),
                    ],
                    observations,
                )
            ]
            r.update(getattr(fam, "counts", {}))
            if not rec["kept"]:
                status = (
                    "skipped"
                    if rec["reason"]
                    not in (
                        "error",
                        "image_build_failed",
                        "input_error",
                        "trials_failed",
                    )
                    else "failed"
                )
                return finish(status, rec["reason"], detail=rec.get("detail"))
            if len(observations) != 4:
                raise RuntimeError("Missing verification evidence")
            td = root / rec["task_id"]
            add_provenance(td, rec)
            h = Task(td)
            if not h.instruction:
                raise RuntimeError("Missing Harbor instruction")
            # Keep the precise offline build recipe and the portable Python image recipe.
            save(
                out / "Dockerfile.offline", (td / "environment/Dockerfile").read_bytes()
            )
            (td / "environment/Dockerfile").write_text(
                Repair().environment_files(c)["Dockerfile"]
            )
            shutil.copytree(td, out / "task", dirs_exist_ok=True)
            Task(out / "task")
            return finish("done", "ok", harbor=h.name)
    finally:
        OBS.reset(ctx)


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        print(now(), arg, "start", flush=True)
        result = convert(arg)
        print(
            now(),
            arg,
            result["status"],
            result.get("reason"),
            str(result.get("detail", ""))[:320],
            result.get("preserved_tests"),
            result.get("new_tests_passed"),
            result.get("elapsed_s"),
            flush=True,
        )
