"""Assemble a Docker archive from the exact published private HF image digests."""

import gzip
import json
import tarfile
from pathlib import Path

from openenv.harbor.images import OCIRegistryClient, parse_image_ref
from portable import sha, verify
from pull_image import CONFIG, IMAGE, add

TMP = Path("/tmp/qualification")


def main():
    wanted = json.loads((TMP / "images.json").read_bytes())
    original = parse_image_ref(IMAGE)
    manifest = []
    with OCIRegistryClient(credential_registry="cr.hf.co", timeout=200) as client:
        desc, base, config = client.resolve_linux_amd64(original)
        assert desc.config["digest"] == CONFIG
        layers = base["layers"]
        assert [x["digest"] for x in layers] == config["rootfs"]["diff_ids"]
        with tarfile.open("/tmp/grade.tar", "w") as archive:
            names = []
            for item in [base["config"], *layers]:
                expected = item["digest"]
                blob = client._get_blob(original, expected)
                assert "sha256:" + sha(blob) == expected and len(blob) == item["size"]
                name = "blobs/sha256/" + expected.split(":")[1]
                add(archive, name, blob)
                names.append(name)
            manifest.append(
                {
                    "Config": names[0],
                    "RepoTags": ["atlas-offline-py:3.12"],
                    "Layers": names[1:],
                }
            )
            for eid, row in wanted.items():
                ref = parse_image_ref(row["image"])
                assert verify(client, base, config, row["image"], row["files"]) == row
                pin, desc, child = client.resolve_linux_amd64(ref)
                assert (
                    pin.image == row["image"]
                    and desc["config"]["digest"] == row["config"]
                )
                config_raw = client._get_blob(ref, row["config"])
                assert (
                    "sha256:" + sha(config_raw) == row["config"]
                    and json.loads(config_raw) == child
                )
                layer = client._get_blob(ref, row["layer"])
                assert "sha256:" + sha(layer) == row["layer"]
                raw = gzip.decompress(layer)
                assert "sha256:" + sha(raw) == child["rootfs"]["diff_ids"][-1]
                cfg_name = "blobs/sha256/" + sha(config_raw)
                layer_name = "blobs/sha256/" + sha(raw)
                add(archive, cfg_name, config_raw)
                add(archive, layer_name, raw)
                manifest.append(
                    {
                        "Config": cfg_name,
                        "RepoTags": ["qualified/" + eid + ":check"],
                        "Layers": [*names[1:], layer_name],
                    }
                )
            add(archive, "manifest.json", json.dumps(manifest).encode())
    print(
        "Verified private registry images and decompressed layers",
        len(wanted),
        flush=True,
    )


if __name__ == "__main__":
    main()
