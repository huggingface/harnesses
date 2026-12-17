"""Testing and terminal verification separated from model and harness processes."""

import fcntl
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import tomllib
import uuid
from pathlib import Path

from harbor.models.task.task import Task
from repo2rlenv.pipelines.trajectory.docker import run_separate_trial

from .convert import ROOT_COMMANDS, starter_for
from .episode import checked_name
from .spec import ENVS, digest, read, save


def _subprocess(args, **kw):
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "DOCKER_HOST",
            "DOCKER_CERT_PATH",
            "DOCKER_CONFIG",
            "DOCKER_TLS_VERIFY",
            "TMPDIR",
            "LANG",
        )
        if k in os.environ
    }
    return subprocess.run(args, env=env, check=kw.pop("check", False), **kw)


def as_tar(files):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for path, text in sorted(files.items()):
            b = text.encode("utf-8")
            info = tarfile.TarInfo(checked_name(path))
            info.size = len(b)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(b))
    return out.getvalue()


def ensure_image(eid):
    """Recreate a previously verified environment on an empty offline daemon."""
    d = ENVS / eid
    r = read(d / "record.json")
    tag = r["image"]
    if r["status"] != "done" or not re.fullmatch(
        r"repo2rlenv-trajectory-repair-[a-z0-9-]+", tag
    ):
        raise ValueError("Expected a verified task")
    with (d / "image.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        args = ["docker", "image", "inspect", "--format", "{{.Id}}", tag]
        cached = _subprocess(args, capture_output=True, text=True, timeout=60)
        if cached.returncode == 0:
            return cached.stdout.strip()
        starter = starter_for(eid)
        if starter.fingerprint != r["fingerprint"]:
            raise ValueError("Starter changed since verification")
        recipe = (d / "Dockerfile.offline").read_bytes()
        if not recipe.startswith(b"FROM atlas-offline-py:3.12\n"):
            raise ValueError("Unexpected base")
        with tempfile.TemporaryDirectory(prefix="rebuild-") as tmp:
            root = Path(tmp)
            (root / "Dockerfile").write_bytes(recipe)
            for name, content in starter.files.items():
                dst = root / "before" / checked_name(name)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")
            _subprocess(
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
                    tmp,
                ],
                check=True,
                timeout=1200,
                capture_output=True,
            )
        return _subprocess(
            args, capture_output=True, text=True, check=True, timeout=60
        ).stdout.strip()


class Execution:
    def __init__(self, eid, folder):
        self.starter = starter_for(eid)
        self.eid = eid
        self.record = read(ENVS / eid / "record.json")
        self.task = ENVS / eid / "task"
        self.harbor = Task(self.task)
        self.image = self.record["image"]
        self.folder = folder
        self.results = []
        assert self.record["status"] == "done"
        assert self.record["fingerprint"] == self.starter.fingerprint
        assert ROOT_COMMANDS[self.starter.root] == self.starter.command

    def check_files(self, files):
        if self.starter.files.keys() != files.keys():
            raise ValueError("project files changed")
        for p in self.starter.protected:
            if files[p] != self.starter.files[p]:
                raise ValueError("protected file changed")

    def check(self, files):
        self.check_files(files)
        root = self.starter.root
        name = "atlas-check-" + uuid.uuid4().hex
        before = time.monotonic()
        cmd = [
            "docker",
            "run",
            "--name",
            name,
            "--rm",
            "--network=none",
            "--memory=768m",
            "--cpus=1",
            "--pids-limit=128",
            "--user=65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--read-only",
            "--tmpfs=/tmp:rw,nosuid,size=64m,mode=1777",
            f"--tmpfs={root}:rw,nosuid,size=32m,mode=1777",
            "--workdir",
            root,
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "HOME=/tmp",
            "-i",
            "atlas-offline-py:3.12",
            "bash",
            "-ec",
            "tar --no-same-owner -xf - && exec timeout 90 " + self.starter.command,
        ]
        try:
            result = _subprocess(
                cmd, input=as_tar(files), capture_output=True, timeout=145
            )
        except subprocess.TimeoutExpired:
            _subprocess(["docker", "rm", "-f", name], capture_output=True, timeout=25)
            raise
        output = (result.stdout + result.stderr).decode("utf-8", "replace")[-24000:]
        output = "\n".join(
            line
            for line in output.splitlines()
            if not line.startswith(
                "WARNING: Your kernel does not support swap limit capabilities"
            )
        )
        if result.returncode not in (0, 1, 2, 5) or "test session starts" not in output:
            save(self.folder / "check_error.txt", output.encode())
            raise RuntimeError("Container check failed: " + str(result.returncode))
        self.results.append(
            {
                "sha256": digest(files),
                "status": result.returncode,
                "elapsed_s": round(time.monotonic() - before, 2),
                "summary": output.strip().splitlines()[-1][:220],
            }
        )
        save(self.folder / "checks.json", self.results)
        return result.returncode, output

    def grade(self, files):
        self.check_files(files)
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="grade-") as tmp:
            base = Path(tmp)
            # The submitted project is materialized from the episode state, never an agent archive.
            submission = base / "submitted"
            submission.mkdir()
            for path, content in files.items():
                dest = submission / checked_name(path)
                dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                dest.write_bytes(content.encode("utf-8"))
            # An empty solution mount prevents any reference data from entering this trial.
            blank = base / "trial"
            (blank / "solution").mkdir(parents=True)
            shutil.copytree(self.task / "tests", blank / "tests")
            config = tomllib.loads((self.task / "task.toml").read_text())
            if config["verifier"]["environment_mode"] != "separate":
                raise ValueError("Requires separate verifier")
            rc, stdout = run_separate_trial(
                self.image,
                blank,
                "set -e\ncp -a /submitted/. /workspace/",
                "bash /tests/test.sh >/tmp/atlas-test.log 2>&1 || { tail -50 /tmp/atlas-test.log; exit 51; }\n"
                "echo ATLAS_DETAILS\ncat /logs/verifier/reward-details.json\necho\necho ATLAS_REWARD\ncat /logs/verifier/reward.txt\n",
                config["artifacts"],
                {submission: "/submitted:ro"},
            )
            if rc or "ATLAS_REWARD" not in stdout:
                save(self.folder / "verify_error.txt", stdout[-6000:].encode())
                raise RuntimeError("Separate verifier did not report a score")
            details, reward = stdout.split("ATLAS_DETAILS\n", 1)[1].split(
                "ATLAS_REWARD\n", 1
            )
            details = json.loads(details.strip())
            score = float(reward.splitlines()[0].strip())
            if (
                details.get("evaluation_status") != "graded"
                or score != details["reward"]
                or score not in (0.0, 1.0)
            ):
                raise RuntimeError("Missing or inconsistent verifier verdict")
            save(
                self.folder / "verifier.json",
                dict(
                    environment=self.eid,
                    project_sha256=digest(files),
                    starter_sha256=self.starter.fingerprint,
                    elapsed_s=round(time.monotonic() - start, 2),
                    **details,
                ),
            )
            return score


if __name__ == "__main__":
    from .convert import candidates, source_for_env
    from .spec import ROOT

    eid = "template--original"
    trial = Execution(eid, ROOT / "smoke")
    print("starter", trial.check(trial.starter.files)[0], flush=True)
    _, choices = candidates(source_for_env(eid))
    files = choices[0].files_at_success
    print("oracle", trial.check(files)[0], flush=True)
    print("grade", trial.grade(files), flush=True)
