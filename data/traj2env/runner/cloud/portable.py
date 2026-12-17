"""Build only public starter layers on top of the exact offline Python runtime.

Run with OpenEnv 1.0.0 after checking each Tasksmith admission receipt.
No mutation of the task trees or evidence produced by the evaluation job.
"""

import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path, PurePosixPath

import httpx
from huggingface_hub.utils import build_hf_headers
from openenv.harbor.images import OCIRegistryClient, parse_image_ref
from pull_image import CONFIG, IMAGE

WORKERS = 6
REPO = "burtenshaw/traj2env-atlas"
DEST = "cr.hf.co/" + REPO
INPUT = Path("private/evolution/tasks")
STAGE = Path("/tmp/for-openenv")
PINS = Path("/tmp/pinned")
RECEIPTS = Path("/tmp/receipts.json")
BASE = "atlas-offline-py@" + IMAGE.split("@")[1]
OUTPUT = Path("/out/portable")
DOCKERFILE = f"""FROM {IMAGE}
WORKDIR /workspace
COPY README.md /workspace/README.md
COPY app/ /workspace/app/
COPY context/ /workspace/context/
COPY checks/ /workspace/checks/
"""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def private():
    response = httpx.get(
        "https://huggingface.co/api/containers/" + REPO,
        headers=build_hf_headers(),
        timeout=45,
    )
    response.raise_for_status()
    assert response.json()["private"] is True


def cli(*args):
    proc = subprocess.run(
        ["openenv", "harbor", "build-images", *map(str, args), "--concurrency", str(WORKERS)],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        msg = (proc.stderr + proc.stdout).replace(os.environ["HF_TOKEN"], "[omitted]")
        print(re.sub(r"https?://\S+[?]\S+", "[URL]", msg[-950:]))
        raise RuntimeError("OpenEnv image operation failed")


def stage(eid):
    source = INPUT / eid
    target = STAGE / eid
    env = source / "environment"
    assert {p.name for p in env.iterdir()} == {"README.md", "app", "context", "checks"}
    files = {}
    for p in env.rglob("*"):
        assert not p.is_symlink()
        if p.is_file():
            assert p.stat().st_size <= 1024**2
            files["workspace/" + p.relative_to(env).as_posix()] = sha(p.read_bytes())
    # Stage only the public environment. No answer, private verifier or probes.
    shutil.copytree(env, target / "environment")
    shutil.copyfile(source / "instruction.md", target / "instruction.md")
    spec = (source / "task.toml").read_text()
    original = f'docker_image = "{BASE}"\n'
    assert spec.count(original) == 1
    (target / "task.toml").write_text(spec.replace(original, ""))
    (target / "environment/Dockerfile").write_text(DOCKERFILE)
    return files


def verify(client, base_manifest, base_config, pin, expected):
    assert re.fullmatch(re.escape(DEST) + r"@sha256:[a-f0-9]{64}", pin)
    ref = parse_image_ref(pin)
    desc, manifest, config = client.resolve_linux_amd64(ref)
    assert desc.image == pin
    assert manifest["layers"][:-1] == base_manifest["layers"]
    assert config["rootfs"]["diff_ids"][:-1] == base_config["rootfs"]["diff_ids"]
    assert config["config"]["WorkingDir"] == "/workspace"
    for field in ("Env", "Entrypoint", "Cmd", "User"):
        assert config["config"].get(field) == base_config["config"].get(field)
    last = manifest["layers"][-1]
    blob = client._get_blob(ref, last["digest"])
    assert "sha256:" + sha(blob) == last["digest"] and len(blob) == last["size"]
    data = gzip.decompress(blob)
    assert "sha256:" + sha(data) == config["rootfs"]["diff_ids"][-1]
    actual = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        for item in tf:
            p = PurePosixPath(item.name)
            assert not p.is_absolute() and ".." not in p.parts
            if item.isdir():
                assert p.parts[:1] == ("workspace",)
                continue
            assert item.isfile() and p.as_posix() not in actual
            actual[p.as_posix()] = sha(tf.extractfile(item).read())
    assert actual == expected, (
        set(actual) - set(expected),
        set(expected) - set(actual),
    )
    return {
        "image": pin,
        "layer": last["digest"],
        "config": desc.config["digest"],
        "files": actual,
        "base": IMAGE,
        "openenv": version("openenv"),
    }


def _verify_all(client, base_manifest, base_config, images):
    # The pinned OpenEnv registry client shares its HTTP pool and locks its
    # credentials. Mutate no caches until all of these read-only checks finish.
    def check(eid):
        pin, expected = images[eid]
        return eid, verify(client, base_manifest, base_config, pin, expected)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return dict(pool.map(check, images))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
        assert path.read_bytes() == raw


def main():
    assert version("openenv") == "1.0.0"
    private()
    snapshot = json.loads(Path("/tmp/audited.json").read_text())
    variants = {x["id"]: x for x in snapshot["variants"]}
    manifest = {}
    with OCIRegistryClient(credential_registry="cr.hf.co", timeout=180) as client:
        desc, base_manifest, base_config = client.resolve_linux_amd64(IMAGE)
        assert desc.config["digest"] == CONFIG
        cached, pending = {}, {}
        for eid, row in variants.items():
            cache = OUTPUT / "verified" / (row["bundle_sha256"] + ".json")
            expected = stage(eid)
            if cache.exists():
                old = json.loads(cache.read_text())
                cached[eid] = (old["image"], expected)
                manifest[eid] = old
                shutil.rmtree(STAGE / eid)
            else:
                pending[eid] = (cache, expected)
        verified = _verify_all(client, base_manifest, base_config, cached)
        assert verified == manifest
        for eid in verified:
            print("Verified cached image", eid)
        if pending:
            print("Building", len(pending), "private starter images")
            cli(
                STAGE,
                "--registry",
                DEST,
                "--private",
                "--no-verify-public",
                "--builder",
                "oci-append",
                "--receipts",
                RECEIPTS,
                "--output-dir",
                PINS,
                "--tag-prefix",
                "atlas-task-",
            )
            cli(PINS, "--verify-only", "--require-digest-pin", "--no-verify-public")
            built = {}
            for eid, (_, expected) in pending.items():
                toml = tomllib.loads((PINS / eid / "task.toml").read_text())
                built[eid] = (toml["environment"]["docker_image"], expected)
            checked = _verify_all(client, base_manifest, base_config, built)
            for eid, (cache, expected) in pending.items():
                result = checked[eid]
                write(cache, result)
                manifest[eid] = result
                print("Verified", eid, result["image"], len(expected), "public files")
            receipts = json.loads(RECEIPTS.read_text())
            write(OUTPUT / "builds" / (sha(RECEIPTS.read_bytes()) + ".json"), receipts)
    private()
    assert set(manifest) == set(variants)
    assert len({r["image"] for r in manifest.values()}) == len(variants)
    folder = "admissions" if "admission_checkpoint" in snapshot else "snapshots"
    write(OUTPUT / folder / (os.environ["INPUT_SHA256"] + ".json"), manifest)
    write(Path("/tmp/portable.json"), manifest)
    print("Verified all", len(manifest), "private starter images")


if __name__ == "__main__":
    main()
