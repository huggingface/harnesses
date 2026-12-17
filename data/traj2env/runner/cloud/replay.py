"""Reproduce the published controls and grades with the shipped starter images.

This job consumes only the published Space package, its publication hashes and
the private OCI digests. It never uses the campaign working tree or provider.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import tomllib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi
from repo2rlenv.pipelines.trajectory.docker import run_separate_trial

from atlas.episode import checked_name
from atlas.evolution.plan import run_ids
from atlas.evolution.runtime import VERIFY, _grade_report, names, starter
from atlas.execution import _subprocess
from atlas.recover import exact_files
from atlas.spec import SPACE, digest, read, save
from cloud.replay_receipt import (
    ARTIFACTS,
    PROBES,
    KEYS,
    binding_for,
    check_record,
    signature,
)
from cloud.release import RELEASES, SLUG, check_portable, download

TMP = Path("/tmp/qualification")


def fetch():
    commit = os.environ["RELEASE_SHA"]
    assert re.fullmatch("[a-f0-9]{40}", commit)
    api = HfApi()
    space = api.space_info(SPACE, revision=commit)
    assert space.private and space.sha == commit
    receipt = read(RELEASES / (commit + ".json"))
    assert receipt["commit"] == commit and receipt["complete_export"]
    raw = download(commit, SLUG + "evidence.zip")
    assert digest(raw) == receipt["hashes"][SLUG + "evidence.zip"]
    wanted = {}
    TMP.mkdir()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert archive.testzip() is None

        def file(name):
            path = SLUG + name
            content = archive.read(path)
            assert digest(content) == receipt["hashes"][path]
            return content

        snapshot = json.loads(file("snapshot.json"))
        assert snapshot["checkpoint"] == receipt["checkpoint"]
        images = json.loads(file("images.json"))
        tasks = [
            row["id"]
            for row in snapshot["variants"]
            if row["round"] == int(os.environ["CHECK_ROUND"])
        ]
        assert len(tasks) == len(set(tasks)) and len(tasks) == int(
            os.environ.get("CHECK_TASKS", "6")
        )
        if assigned := os.environ.get("CHECK_EID"):
            if assigned not in tasks:
                raise ValueError("Assigned image is not in this published round")
            tasks = [assigned]
        for eid in tasks:
            assert re.fullmatch("(queue|catalog|telemetry)--ts-[ab]{1,6}", eid)
            folder = TMP / eid
            bundle = file(f"bundles/{eid}.zip")
            binding, expected = binding_for(file, eid, images[eid], bundle, folder)
            ticket = ARTIFACTS / eid / (digest(binding) + ".json")
            if ticket.exists():
                check_record(read(ticket), eid, binding, expected)
                print("Verified earlier replay", eid, flush=True)
                continue
            check_portable(
                eid,
                bundle,
                binding["image"],
                archive.read(f"scored/{eid}/instruction.md").decode(),
            )
            with zipfile.ZipFile(io.BytesIO(bundle)) as z:
                assert len(z.namelist()) == len(set(z.namelist()))
                for entry in z.infolist():
                    path = PurePosixPath(entry.filename)
                    assert not path.is_absolute() and ".." not in path.parts
                    assert (entry.external_attr >> 16) & 0o170000 == 0o100000
                    assert 0 <= entry.file_size <= 1024**2
                    dest = folder / "bundle" / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(entry))
            save(folder / "cases.json", {"expected": expected, "binding": binding})
            wanted[eid] = images[eid]
    save(TMP / "images.json", wanted)
    print(
        "Verified published evidence",
        commit,
        "tasks",
        len(tasks),
        "pending",
        len(wanted),
        flush=True,
    )
    if not wanted:
        (TMP / "done").touch()


def run_case(task, tag, artifact, case, submission=None):
    cmd = "set -euo pipefail\ncd /workspace\n"
    with tempfile.TemporaryDirectory(prefix="verified-") as path:
        root = Path(path)
        (root / "solution").mkdir()
        shutil.copytree(task / "tests", root / "tests")
        mounts = {}
        if submission is not None:
            # Apply only changed files. Every other byte must come from the image.
            for name, content in submission.items():
                target = root / "changes" / checked_name(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content.encode())
            if submission:
                mounts[root / "changes"] = "/changes:ro"
                cmd += "cp -a /changes/. .\n"
        elif PROBES[case]:
            shutil.copyfile(task / PROBES[case], root / "solution/check.sh")
            cmd += "bash /solution/check.sh\n"
        rc, output = run_separate_trial(tag, root, cmd, VERIFY, artifact, mounts)
    if rc:
        raise RuntimeError(f"Portable verifier infrastructure error {case} ({rc})")
    return signature(_grade_report(output, names(task), solver=submission is not None))


def _checked_cases(eid, expected, evaluate):
    cases = [*PROBES, *run_ids(eid)]
    assert len(cases) == len(set(cases)) == 11 and set(expected) == set(cases)
    workers = int(os.environ.get("REPLAY_CASE_WORKERS", "1"))
    if workers not in (1, 2):
        raise ValueError("REPLAY_CASE_WORKERS must be 1 or 2")

    def checked(case):
        started = time.monotonic()
        result = evaluate(case)
        different = [k for k in KEYS if result[k] != expected[case][k]]
        if different:
            raise ValueError(f"{eid} {case} differs on {different}")
        elapsed = time.monotonic() - started
        print(f"Replay case matched {eid} {case} {elapsed:.2f}s", flush=True)
        return result

    # run_case allocates an isolated temporary tree. Repo2RLEnv creates a
    # fresh uniquely named agent container and verifier for each call.
    if workers == 1:
        return {case: checked(case) for case in cases}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(cases, pool.map(checked, cases), strict=True))


def replay(eid, image):
    folder = TMP / eid
    task = folder / "bundle"
    data = read(folder / "cases.json")
    expected = data["expected"]
    binding = data["binding"]
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["environment"]["docker_image"] == binding["image"] == image["image"]
    assert config["verifier"]["environment_mode"] == "separate"
    artifact = config["artifacts"]
    assert [a["source"] for a in artifact] == ["/workspace"]
    tag = "qualified/" + eid + ":check"
    config_id = _subprocess(
        ["docker", "image", "inspect", tag, "--format", "{{.Id}}"],
        capture_output=True,
        check=True,
        text=True,
        timeout=60,
    ).stdout.strip()
    assert config_id == image["config"] == binding["config"]
    desc = starter(task)
    assert {
        "workspace/" + k: digest(v.encode()) for k, v in desc.files.items()
    } == image["files"]

    def evaluate(case):
        changes = None
        if case not in PROBES:
            trace = (folder / (case + ".json")).read_bytes()
            meta = binding["submissions"][case]
            assert digest(trace) == meta["trace_sha256"]
            final = exact_files(json.loads(trace), desc)
            assert (
                digest(final) == meta["final_sha256"]
                and final.keys() == desc.files.keys()
            )
            changes = {k: v for k, v in final.items() if v != desc.files[k]}
            assert set(changes) <= desc.editable
        return run_case(task, tag, artifact, case, changes)

    started = time.monotonic()
    observed = _checked_cases(eid, expected, evaluate)
    print(
        "Checked replay cases", eid, "workers", os.getenv("REPLAY_CASE_WORKERS", "1"),
        "seconds", round(time.monotonic() - started, 2), flush=True,
    )
    receipt = {
        "source": os.environ["SOURCE_COMMIT"],
        "space_revision": os.environ["RELEASE_SHA"],
        "task": eid,
        "binding": binding,
        "observed": observed,
        "offline": True,
        "separate_verifier": True,
    }
    check_record(receipt, eid, binding, expected)
    target = ARTIFACTS / eid / (digest(binding) + ".json")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(receipt, sort_keys=True, indent=2))
    check_record(read(target), eid, binding, expected)
    print(
        "Image replay matched", eid, "5 controls, 6 trials", digest(binding), flush=True
    )


def run():
    assert not any(key in os.environ for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"])
    images = read(TMP / "images.json")
    for eid, image in images.items():
        replay(eid, image)
    print("Verified all portable replays", len(images), flush=True)


if __name__ == "__main__":
    {"fetch": fetch, "run": run}[sys.argv[1]]()
