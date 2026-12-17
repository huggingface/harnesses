"""Checkpoint non-secret experiment state, with a consistent SQLite backup."""

import fcntl
import hashlib
import shutil
import sqlite3
import tarfile
import tempfile
from pathlib import Path

from .meter import DB
from .spec import REV, ROOT, now, read, save

DEST = Path("/data/workspaces/atlas-matrix")


def backup():
    DEST.mkdir(exist_ok=True, mode=0o700)
    with (ROOT / "checkpoint.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            base = Path(tmp)
            db = base / "usage.sqlite"
            with sqlite3.connect(DB) as src, sqlite3.connect(db) as dst:
                src.backup(dst)
            # Do not let a concurrent build rename its bundle between our
            # directory scans and leave a receipt without its exact task.
            evolution = ROOT / "evolution"
            admitted = {p.stem for p in (evolution / "receipts").glob("*.json")}
            # Pin the status before enumerating outputs. A completed status
            # can only appear after the full set of outputs has been saved.
            records = {}
            for row in (evolution / "runs").glob("*/record.json"):
                try:
                    raw = row.read_bytes()
                except FileNotFoundError:  # an ungraded attempt is being archived
                    continue
                rid = row.parent.name
                if rid.split("--by--")[0] in admitted:
                    copy = base / rid / "record.json"
                    copy.parent.mkdir()
                    copy.write_bytes(raw)
                    records[rid] = copy
            p = base / "checkpoint.tar.gz"
            with tarfile.open(p, "w:gz", compresslevel=3) as tar:
                tar.add(db, arcname="usage.sqlite")
                for rid, copy in records.items():
                    tar.add(copy, arcname=f"evolution/runs/{rid}/record.json")
                for name in (
                    "rates.json",
                    "published.json",
                    "inputs/manifest.json",
                    "audit.json",
                ):
                    if (ROOT / name).is_file():
                        tar.add(ROOT / name, arcname=name)
                for folder in ("envs", "runs", "pilot", "evolution"):
                    for f in (ROOT / folder).rglob("*"):
                        parts = f.relative_to(ROOT).parts
                        if (
                            folder == "evolution"
                            and len(parts) > 1
                            and parts[1] in ("build", "publication", "scratch", "cache")
                        ):
                            continue
                        if folder == "evolution" and len(parts) > 2:
                            if parts[1] == "tasks" and parts[2] not in admitted:
                                continue
                            if parts[1] == "receipts" and f.stem not in admitted:
                                continue
                            if parts[1] == "runs" and (
                                parts[2] not in records or parts[3:] == ("record.json",)
                            ):
                                continue
                        is_task = (
                            len(parts) > 3 and parts[0] == "envs" and parts[2] == "task"
                        )
                        is_task = is_task or (
                            len(parts) > 3
                            and folder == "evolution"
                            and parts[1] in {"parents", "tasks"}
                        )
                        if is_task and f.is_file() and not f.is_symlink():
                            tar.add(
                                f, arcname=str(f.relative_to(ROOT)), recursive=False
                            )
                            continue
                        if (
                            not f.is_file()
                            or f.is_symlink()
                            or "native" in f.parts
                            or f.name.startswith(("tmp", "."))
                        ):
                            continue
                        if f.suffix in (".txt", ".lock", ".log"):
                            continue
                        # Each live file is atomically replaced. Pin its inode so
                        # the header and body always describe the same version.
                        try:
                            with f.open("rb") as source:
                                info = tar.gettarinfo(
                                    fileobj=source, arcname=str(f.relative_to(ROOT))
                                )
                                tar.addfile(info, source)
                        except FileNotFoundError:
                            # An ungraded retry can move the failed attempt while
                            # a different sibling is being checkpointed. Only the
                            # final quiescent backup is eligible for publication.
                            if parts[:2] != ("evolution", "runs"):
                                raise
            checksum = hashlib.sha256(p.read_bytes()).hexdigest()
            slot = 1
            idx = DEST / "latest.json"
            if idx.exists():
                slot = 1 - int(read(idx)["slot"])
            dest = DEST / f"results-{slot}.tar.gz"
            shutil.copyfile(p, dest)
            if hashlib.sha256(dest.read_bytes()).hexdigest() != checksum:
                raise OSError("checkpoint verification failed")
            save(idx, {"slot": slot, "revision": REV, "sha256": checksum, "at": now()})
            print("Checkpoint", dest.name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    backup()
