"""Warm guests on frozen evidence, with no ledger access before handoff."""

import os
import re
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

from atlas.restore import extract_checked
from atlas.spec import ROOT, read


def frozen():
    key = os.environ["INPUT_SHA256"]
    assert re.fullmatch("[0-9a-f]{64}", key)
    data = Path("/out/frozen") / key
    assert read(data / "latest.json")["sha256"] == key
    extract_checked(data, ROOT)
    print("Preflight uses only frozen evidence", key, flush=True)


def handoff():
    previous = os.environ["ATLAS_WAIT_FOR"]
    assert re.fullmatch("[0-9a-f]{24}", previous)
    path = Path("/out/transfers") / (os.environ["ATLAS_TRANSFER"] + ".json")
    # Only the operator can supply this permission after checking the ledger.
    print("Preflight complete. Waiting for verified transfer.", file=sys.stderr, flush=True)
    for _ in range(180):
        if path.is_file():
            break
        time.sleep(5)
    record = read(path)
    key = record["sha256"]
    assert re.fullmatch("[0-9a-f]{64}", key)
    assert record["previous"] == previous and record["source"] == os.environ["SOURCE_COMMIT"]
    api = HfApi()
    assert api.inspect_job(job_id=previous, namespace="burtenshaw").status.stage in {"ERROR", "COMPLETED"}
    index = read(Path("/out/state/latest.json"))
    report = read(Path("/out/progress/latest.json"))
    assert report["checkpoint"] == index == read(Path("/out/frozen") / key / "latest.json")
    assert report["pending"] == [] and index["sha256"] == key
    assert report["audit"]["trials"] == record["grades"]
    assert report["audit"]["rounds"] == record["rounds"]
    assert report["source_commit"] == record["previous_source"]
    ROOT.rename(ROOT.parent / "preflight-only")
    print(key)


if __name__ == "__main__":
    {"frozen": frozen, "handoff": handoff}[sys.argv[1]]()
