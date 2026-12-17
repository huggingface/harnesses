"""Fold durable receipts into a restored, quiescent copy after a manager interruption."""

from __future__ import annotations

import json
import math
import tarfile

from ..meter import totals, transaction
from ..spec import CELLS, digest, now, read, save
from .journal import DURABLE, JOURNAL
from .plan import BASE, BUNDLES, RECORDS, TRIALS, parse


def provider_records(path):
    rows = {}
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        obj = json.loads(line)
        eid, cell = obj["run"].split("--by--")
        parse(eid)
        assert CELLS[cell][1] == obj["model"]
        cid = obj["cid"]
        assert len(cid) == 32 and obj["reserved"] >= 0 and obj["usd"] >= 0
        if cid in rows:
            old = rows[cid]
            assert old["finish"] is None and old["reserved"] + 1e-9 >= obj["usd"]
            assert all(
                old[k] == obj[k] for k in ("run", "ts", "cid", "model", "pricing")
            )
        rows[cid] = obj
    return rows


def restore():
    # Use only with no live provider requests or solver processes.
    if not (BASE / "recovery.json").exists() and (DURABLE / "recovery.json").is_file():
        save(BASE / "recovery.json", read(DURABLE / "recovery.json"))
    rows = provider_records(JOURNAL)
    for log in sorted((DURABLE / "requests").glob("*.jsonl")):
        parse(log.stem)
        batch = provider_records(log)
        assert not rows.keys() & batch.keys()
        assert all(r["run"].split("--by--")[0] == log.stem for r in batch.values())
        rows.update(batch)
    if not rows:
        raise ValueError("Missing request receipts")
    with transaction() as conn:
        recorded = {
            r[0] for r in conn.execute("select cid from calls where run like '%--ts-%'")
        }
    assert recorded <= rows.keys(), "Checkpoint contains unjournalled requests"
    with transaction() as conn:
        cols = [r[1] for r in conn.execute("pragma table_info(calls)")]
        for cid, row in rows.items():
            assert set(row) == set(cols)
            old = conn.execute("SELECT * FROM calls WHERE cid=?", (cid,)).fetchone()
            if old is not None and old["finish"]:
                assert dict(old) == row or (
                    row["status"] == "inflight" and old["status"] == "interrupted"
                )
                continue
            if not row["finish"]:
                row.update(status="interrupted", finish=now())
            conn.execute(
                "INSERT OR REPLACE INTO calls VALUES ("
                + ",".join("?" for _ in cols)
                + ")",
                tuple(row[k] for k in cols),
            )
    restored = 0
    for package in sorted((DURABLE / "completed").glob("*.tar.gz")):
        rid = package.name.removesuffix(".tar.gz")
        eid, cell = rid.split("--by--")
        parse(eid)
        assert (
            cell in CELLS
            and (RECORDS / (eid + ".json")).is_file()
            and (BUNDLES / eid).is_dir()
        )
        folder = TRIALS / rid
        with tarfile.open(package, "r:gz") as tar:
            assert len(tar.getmembers()) == 5 and all(m.isfile() for m in tar)
            assert set(tar.getnames()) == {
                "record.json",
                "trajectory.json",
                "checks.json",
                "verifier.json",
                "harness.json",
            }
            data = {n: tar.extractfile(n).read() for n in tar.getnames()}
        r = json.loads(data["record.json"])
        assert r["id"] == rid and r["status"] == "done"
        assert r["trace_sha256"] == digest(json.loads(data["trajectory.json"]))
        assert r["reward"] == json.loads(data["verifier.json"])["reward"]
        local = folder / "record.json"
        if local.is_file() and read(local)["status"] == "done":
            for name, raw in data.items():
                if digest(read(folder / name)) != digest(json.loads(raw)):
                    raise ValueError(
                        f"Conflicting completed archive for {rid} in {name}"
                    )
            continue
        assert math.isclose(r["cost_usd"], totals(rid)["spent_usd"], abs_tol=1e-10)
        for f in [
            "checks.json",
            "trajectory.json",
            "verifier.json",
            "harness.json",
            "record.json",
        ]:
            save(folder / f, data[f])
        restored += 1
    for r in rows.values():
        rid = r["run"]
        p = TRIALS / rid / "record.json"
        if p.exists() and read(p)["status"] != "running":
            continue
        eid, cell = rid.split("--by--")
        prior = (
            read(p)
            if p.exists()
            else {
                "id": rid,
                "cell": cell,
                "env": eid,
                "stage": "evaluation",
                "seed": eid.split("--")[0],
                "attempt": 1,
            }
        )
        save(
            p,
            dict(
                prior,
                status="failed",
                reason="manager interruption before archived submission",
            ),
        )
    print(
        "Reconciled",
        len(rows),
        "requests and recovered",
        restored,
        "complete trial archives.",
    )


if __name__ == "__main__":
    restore()
