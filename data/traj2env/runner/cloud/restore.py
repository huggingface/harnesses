"""Restore from the job's private bucket and check scores before starting new work."""

import os
from pathlib import Path

from atlas.checkpoint import DEST
from atlas.evolution.audit import audit
from atlas.evolution.journal import JOURNAL
from atlas.evolution.recover import provider_records, restore
from atlas.meter import transaction
from atlas.restore import extract_checked
from atlas.spec import INPUTS, ROOT, digest, fetch, read


def main():
    expected = os.environ["INPUT_SHA256"]
    path = DEST if (DEST / "latest.json").is_file() else Path("/out/initial")
    index = read(path / "latest.json")
    if index["sha256"] != expected:
        raise RuntimeError("A newer checkpoint needs reconciliation before resuming.")
    extract_checked(path, ROOT)
    original = read(INPUTS / "manifest.json")
    fetch()
    assert read(INPUTS / "manifest.json") == original
    if path != DEST:
        ledger = path / "evolution/provider-events.jsonl"
        assert (
            digest(ledger.read_bytes())
            == "c5e2840770ac6a451a2285becf7e25e8547cd0210c03aaa9598ddf59fe7f4576"
        )
        with transaction() as con:
            d = {
                r["cid"]: dict(r)
                for r in con.execute("select * from calls where run like '%--ts-%'")
            }
        assert provider_records(ledger) == d and len(d) == 310
        if not JOURNAL.exists():
            JOURNAL.parent.mkdir(exist_ok=True, parents=True)
            JOURNAL.write_bytes(ledger.read_bytes())
        assert JOURNAL.read_bytes() == ledger.read_bytes()
    restore()
    info = audit()
    if path != DEST:
        assert (info["trials"], info["passed"], info["controls"]) == (17, 15, 15)
    print(
        "Restored",
        info["trials"],
        "trials and",
        info["combined_ledger"]["requests"],
        "requests",
        flush=True,
    )


if __name__ == "__main__":
    main()
