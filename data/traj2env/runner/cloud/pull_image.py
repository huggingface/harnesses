"""Reconstruct the original Docker archive from authenticated HFCR content."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

from openenv.harbor.images import OCIRegistryClient, parse_image_ref

PIN = "sha256:4e5cf42277a27d2d88bf76aa6d8e86284e3a23ddb6f5b943cfc7a451be082c41"
CONFIG = "sha256:349bcd1e1f7cd5353cc78517d1e0bdd9617fce2001ddf89dcf9dd6ed1c0759a4"
IMAGE = "cr.hf.co/burtenshaw/traj2env-atlas@" + PIN


def add(tf, name, raw):
    f = tarfile.TarInfo(name)
    f.size = len(raw)
    tf.addfile(f, io.BytesIO(raw))


def main():
    ref = parse_image_ref(IMAGE)
    with OCIRegistryClient(credential_registry="cr.hf.co", timeout=200) as c:
        resolved, manifest, config = c.resolve_linux_amd64(ref)
        assert resolved.registry_digest == PIN and resolved.config["digest"] == CONFIG
        layers = manifest["layers"]
        assert config["rootfs"]["diff_ids"] == [r["digest"] for r in layers]
        archive = Path("/tmp/grade.tar")
        names = []
        with tarfile.open(archive, mode="w") as t:
            for d in [manifest["config"], *layers]:
                expected = d["digest"]
                raw = c._get_blob(ref, expected)
                assert (
                    len(raw) == d["size"]
                    and "sha256:" + hashlib.sha256(raw).hexdigest() == expected
                )
                name = "blobs/sha256/" + expected.split(":")[1]
                add(t, name, raw)
                names.append(name)
            m = [
                {
                    "Config": names[0],
                    "RepoTags": ["atlas-offline-py:3.12"],
                    "Layers": names[1:],
                }
            ]
            add(t, "manifest.json", json.dumps(m).encode())
        print(
            "Downloaded and verified",
            resolved.image,
            resolved.config["digest"],
            flush=True,
        )


if __name__ == "__main__":
    main()
