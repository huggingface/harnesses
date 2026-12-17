"""Publish a verified, private snapshot to the job volume at every batch boundary."""

import json
import os
from pathlib import Path

from atlas.checkpoint import DEST, backup
from atlas.evolution.audit import audit
from atlas.evolution.plan import BASE, ROUNDS, SELECTION, TRIALS
from atlas.evolution.presentation import analyze
from atlas.evolution.rounds import run
from atlas.spec import digest, now, read


def report(done=False):
    a = audit(complete=done, scan=done)
    data = analyze(a)
    out = Path("/out/progress")
    out.mkdir(exist_ok=True, parents=True)
    data["source_commit"] = os.environ["SOURCE_COMMIT"]
    data["checkpoint"] = read(DEST / "latest.json")
    data["pending"] = [
        read(p) for p in TRIALS.glob("*/record.json") if read(p)["status"] != "done"
    ]
    data["rejections"] = [
        {
            "id": v["id"],
            "stage": v["gate"]["failure_stage"],
            "reason": v["gate"]["failure_reason"],
        }
        for v in (read(p) for p in (BASE / "rejections").glob("*/*.json"))
    ]
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
    file = out / f"snapshot-{a['trials']:03d}.json"
    file.write_bytes(raw)
    assert file.read_bytes() == raw
    (out / "latest.json").write_bytes(raw)
    print(
        now(),
        "Evidence",
        a["rounds"],
        "rounds",
        a["trials"],
        "grades",
        a["passed"],
        "passes",
        a["controls"],
        "controls",
        round(a["combined_ledger"]["spent_usd"], 6),
        "USD",
        flush=True,
    )
    return data


def freeze_checkpoint():
    # A release job gets an immutable checkpoint. It never has to chase alternating
    # live slots while the controller advances to the next pair of children.
    index = read(DEST / "latest.json")
    key = index["sha256"]
    directory = Path("/out/frozen") / key
    directory.mkdir(parents=True, exist_ok=True)
    name = f"results-{index['slot']}.tar.gz"
    archive = (DEST / name).read_bytes()
    assert digest(archive) == key
    dest = directory / name
    if not dest.exists():
        dest.write_bytes(archive)
    assert digest(dest.read_bytes()) == key
    for target, obj in (
        ("source.json", {"commit": os.environ["SOURCE_COMMIT"]}),
        ("latest.json", index),
    ):
        f = directory / target
        if not f.exists():
            f.write_text(json.dumps(obj))
        assert read(f) == obj
    print("Frozen checkpoint", key, flush=True)


def main():
    freeze_checkpoint()
    data = report()
    try:
        for i in range(1, ROUNDS + 1):
            if (SELECTION / f"round-{i}.json").exists():
                continue
            run(i, workers=int(os.environ.get("ATLAS_WORKERS", "4")), on_batch=report)
            freeze_checkpoint()
            data = report()
    finally:
        backup()
        freeze_checkpoint()
        report()
    assert data["audit"]["rounds"] == ROUNDS
    report(True)
    backup()
    freeze_checkpoint()


if __name__ == "__main__":
    main()
