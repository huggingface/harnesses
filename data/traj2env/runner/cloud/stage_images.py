"""Prepare only newly admitted starters while their solver trials are running."""

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.evolution.audit import checked_task
from atlas.evolution.plan import RECORDS, tasks
from atlas.restore import extract_checked
from atlas.spec import ROOT, digest, read, save


def main():
    key = os.environ["INPUT_SHA256"]
    slot = int(os.environ["INPUT_SLOT"])
    assert slot in (0, 1)
    source = Path("/out/state")
    # Capture an immutable local copy before verification. A concurrent slot
    # replacement always fails the checksum instead of mixing generations.
    with TemporaryDirectory() as name:
        target = Path(name)
        index = read(source / "latest.json")
        assert index["sha256"] == key and index["slot"] == slot
        archive = f"results-{slot}.tar.gz"
        shutil.copyfile(source / archive, target / archive)
        save(target / "latest.json", index)
        extract_checked(target, ROOT)

    n = int(os.environ["IMAGE_ROUND"])
    variants = []
    for eid in tasks(n):
        receipt = RECORDS / (eid + ".json")
        if not receipt.is_file():
            continue
        checked_task(eid)
        sha = read(receipt)["gate"]["bundle_sha256"]
        variants.append(dict(id=eid, bundle_sha256=sha))
    assert len(variants) == int(os.environ["IMAGE_TASKS"]) > 0
    assert len({v["bundle_sha256"] for v in variants}) == len(variants)
    data = dict(admission_checkpoint=key, variants=variants)
    save(Path("/tmp/audited.json"), data)
    print("Validated admissions for private image build", n, len(variants), digest(data))


if __name__ == "__main__":
    main()
