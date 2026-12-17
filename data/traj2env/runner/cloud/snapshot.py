"""Re-audit a single frozen checkpoint in an independent HF Job."""

import os
from pathlib import Path

from atlas.evolution.audit import audit
from atlas.evolution.plan import ROUNDS, SELECTION
from atlas.evolution.presentation import analyze
from atlas.restore import extract_checked
from atlas.spec import ROOT, digest, read, save


def main():
    directory = Path("/out") / os.environ["SNAPSHOT_DIR"]
    index = read(directory / "latest.json")
    assert index["sha256"] == os.environ["INPUT_SHA256"]
    extract_checked(directory, ROOT)
    complete = (SELECTION / f"round-{ROUNDS}.json").exists()
    info = audit(complete=complete, scan=True)
    data = analyze(info)
    data["checkpoint"] = index
    data["export_commit"] = os.environ["SOURCE_COMMIT"]
    data["export_archive_sha256"] = digest(Path("/tmp/source.tgz").read_bytes())
    if (directory / "source.json").is_file():
        source = read(directory / "source.json")["commit"]
        assert len(source) == 40 and int(source, 16) > 0
        data["checkpoint_controller"] = {
            "commit": source,
            "archive_sha256": digest(
                (Path("/out/source") / ("runner-" + source + ".tar.gz")).read_bytes()
            ),
        }
    data["runtime_images"] = read(Path("/out/images-v2/pins.json"))
    assert data["runtime_images"] == read(Path("/out/rebuild/pins.json"))
    save(Path("/tmp/audited.json"), data)
    print("Independently checked", len(data["variants"]), "admitted variants")


if __name__ == "__main__":
    main()
