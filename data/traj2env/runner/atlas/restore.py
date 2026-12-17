"""Validate a private checkpoint, then restore it into an empty project on request."""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
import tarfile
import tempfile
from pathlib import Path

from .checkpoint import DEST
from .spec import REV, ROOT, digest, read


def extract_checked(directory: Path, target: Path):
    index = read(directory / "latest.json")
    if index["slot"] not in (0, 1) or index["revision"] != REV:
        raise ValueError("Incompatible checkpoint")
    archive = directory / f"results-{index['slot']}.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != index["sha256"]:
        raise ValueError("Checksum mismatch")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Refusing to overwrite an existing project")
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tarfile.open(archive, "r:gz") as stream:
        for member in stream:
            parts = Path(member.name).parts
            if (
                not parts
                or ".." in parts
                or not member.isfile()
                or parts[0]
                not in {
                    "usage.sqlite",
                    "inputs",
                    "runs",
                    "envs",
                    "rates.json",
                    "published.json",
                    "pilot",
                    "audit.json",
                    "evolution",
                }
            ):
                raise ValueError("Unexpected checkpoint entry")
            stream.extract(member, target, filter="data")
    with sqlite3.connect(
        "file:" + str(target / "usage.sqlite") + "?mode=ro", uri=True
    ) as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Invalid ledger")
    if read(target / "inputs/manifest.json")["revision"] != REV:
        raise ValueError("Different source revision")
    samples = envs = 0
    for item in (target / "runs").glob("*/record.json"):
        row = read(item)
        if row["status"] != "done":
            continue
        if digest(read(item.parent / "trajectory.json")) != row["trace_sha256"]:
            raise ValueError("Damaged trace")
        v = read(item.parent / "verifier.json")
        if v["project_sha256"] != row["final_sha256"] or v["reward"] != row["reward"]:
            raise ValueError("Damaged verdict")
        samples += 1
    for item in (target / "envs").glob("*/record.json"):
        row = read(item)
        if row["status"] != "done":
            continue
        for path in [
            "task/task.toml",
            "task/instruction.md",
            "task/environment/Dockerfile",
            "task/tests/test.sh",
            "task/solution/solve.sh",
            "Dockerfile.offline",
        ]:
            if not (item.parent / path).is_file():
                raise ValueError("Incomplete task " + item.parent.name + " " + path)
        if ROOT != target:
            base = ROOT / "envs" / item.parent.name / "task"
            if base.is_dir():
                for original in base.rglob("*"):
                    if not original.is_file():
                        continue
                    copy = item.parent / "task" / original.relative_to(base)
                    if copy.read_bytes() != original.read_bytes():
                        raise ValueError("Different task content")
        envs += 1
    print(
        f"Verified {samples} completed trials and {envs} task folders as of {index['at']}."
    )
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--directory", type=Path, default=DEST)
    p.add_argument("--restore", action="store_true")
    args = p.parse_args()
    if args.restore:
        extract_checked(args.directory, ROOT)
        print(
            "Restore complete. Fetch the pinned dataset with authorized Hub access before running trials."
        )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            extract_checked(args.directory, Path(tmp))
