"""Write small, private recovery records to the durable workspace during trials."""

import io
import json
import os
import tarfile
from pathlib import Path

from ..spec import ROOT, read, save

DURABLE = Path("/data/workspaces/atlas-matrix/evolution")
JOURNAL = DURABLE / "provider-events.jsonl"


def hold():
    path = ROOT / "evolution/recovery.json"
    if not path.exists():
        return 0.0
    rec = read(path)
    amount = rec["allowance_usd"]
    if not sum(rec["per_cell_limit_usd"].values()) <= amount < 500:
        raise ValueError("Invalid allowance")
    return amount


def record(con, cid):
    # The SQLite transaction serializes writers. Journal the reservation first and
    # the usage as soon as received. Request and response bodies are never stored here.
    row = dict(con.execute("select * from calls where cid=?", (cid,)).fetchone())
    if "--ts-" not in row["run"]:
        return
    DURABLE.mkdir(mode=0o700, exist_ok=True, parents=True)
    data = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
    from .plan import parse

    eid, _ = row["run"].split("--by--")
    parse(eid)
    target = DURABLE / "requests" / (eid + ".jsonl")
    target.parent.mkdir(exist_ok=True, mode=0o700)
    with target.open("ab", buffering=0) as f:
        if f.write(data) != len(data):
            raise OSError("Incomplete usage journal")
        os.fsync(f.fileno())


def archive(folder):
    if not folder.is_relative_to(ROOT / "evolution/runs"):
        raise ValueError("Unexpected location")
    files = [
        "record.json",
        "trajectory.json",
        "verifier.json",
        "harness.json",
        "checks.json",
    ]
    if read(folder / "record.json")["status"] != "done":
        raise ValueError("Only completed attempts")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=3) as t:
        for f in files:
            t.add(folder / f, arcname=f, recursive=False)
    save(DURABLE / "completed" / (folder.name + ".tar.gz"), buf.getvalue())
