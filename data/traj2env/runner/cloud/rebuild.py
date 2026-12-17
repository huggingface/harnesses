"""Optional reconstruction of the pinned private images on an ephemeral HF CPU Job."""

import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import tarfile
import tomllib
from pathlib import Path

import httpx
from huggingface_hub.utils import build_hf_headers
from openenv.harbor.images import (
    OCIRegistryClient,
    ensure_hf_container_repo,
    parse_image_ref,
)

print("OpenEnv", importlib.metadata.version("openenv"))
repo = "burtenshaw/traj2env-atlas"
dest = "cr.hf.co/" + repo
shared = "sha256:4e5cf42277a27d2d88bf76aa6d8e86284e3a23ddb6f5b943cfc7a451be082c41"
config = "sha256:349bcd1e1f7cd5353cc78517d1e0bdd9617fce2001ddf89dcf9dd6ed1c0759a4"
out = Path("/out/rebuild")
out.mkdir(exist_ok=True, parents=True)


def write(name, d):
    (out / name).write_text(json.dumps(d, indent=2))


def check():
    r = httpx.get(
        "https://huggingface.co/api/containers/" + repo,
        headers=build_hf_headers(),
        timeout=30,
    )
    r.raise_for_status()
    assert r.json()["private"] is True
    print("Private repository verified", repo)


ensure_hf_container_repo(repo, private=True)
check()
archive = Path("/original/atlas-offline-py.tar.gz")
assert (
    hashlib.sha256(archive.read_bytes()).hexdigest()
    == "14d44f4695ce4d073c34bd76c71562bb7844a4a9b57754eeaa0514525eb59d9c"
)
tag = "grade-" + shared[7:19]
ref = parse_image_ref(dest + ":" + tag)
with (
    tarfile.open(archive, mode="r:gz") as t,
    OCIRegistryClient(credential_registry="cr.hf.co", timeout=200) as c,
):

    def content(d):
        b = t.extractfile("blobs/sha256/" + d.split(":")[1]).read()
        assert "sha256:" + hashlib.sha256(b).hexdigest() == d
        return b

    doc = content(shared)
    m = json.loads(doc)
    assert m["config"]["digest"] == config
    for item in [m["config"], *m["layers"]]:
        data = content(item["digest"])
        assert len(data) == item["size"]
        c._upload_blob(ref, item["digest"], data)
        print("Verified layer", item["digest"][:19], len(data))
    assert c._put_manifest(ref, tag, doc, m["mediaType"]) == shared
    retrieved, _, _ = c.resolve_linux_amd64(dest + ":" + tag)
    assert (
        retrieved.config["digest"] == config
        and retrieved.config["sha256"] == config[7:]
        and retrieved.registry_digest == shared
    )
    print("Original grading image", retrieved.image)
    write(
        "grade.json", {"image": retrieved.image, "config": retrieved.config, "tag": tag}
    )
root = Path("/tmp/tasks")


def task(n):
    p = root / n
    (p / "environment").mkdir(parents=True, exist_ok=True)
    (p / "instruction.md").write_text(
        "Atlas runtime image for the controlled evaluation."
    )
    (p / "task.toml").write_text(
        'schema_version = "1.3"\n[task]\nname = "atlas/'
        + n
        + '"\n[environment]\n'
        + ('docker_image = "' + dest + "@" + shared + '"\n' if n == "grade" else "")
    )
    return p / "environment"


task("grade")
env = task("controller")
packages = []
for name, v, sub, single in [
    ("node-linux-x64", "24.24.0", "node", "bin/node"),
    ("jiti", "2.7.0", "pi-coding-agent/node_modules/jiti", ""),
    ("opencode-linux-x64", "1.19.6", "opencode", "bin/opencode"),
    ("@earendil-works/pi-coding-agent", "1.10.0", "pi-coding-agent", ""),
]:
    u = "https://registry.npmjs.org/" + name + "/" + v
    dist = httpx.get(u, timeout=45).raise_for_status().json()["dist"]
    assert dist["tarball"].startswith("https://registry.npmjs.org/")
    assert dist["integrity"].startswith("sha512-")
    packages.append([dist["tarball"], dist["integrity"], sub, single])
    print(name, v, dist["integrity"][:22])
assert (
    hashlib.sha256(json.dumps(packages).encode()).hexdigest()
    == "9e8dca4fbe6da82be71798d1788b170037be4dd2835deb9249dd4b9547e49abf"
)
(env / "clients.lock.json").write_text(json.dumps(packages))
script = """import base64, json, io, hashlib, tarfile, urllib.request, os
from pathlib import Path
assert os.geteuid()==0
for url, check, sub, single in json.loads(Path('/opt/clients.lock.json').read_text()):
    assert url.startswith('https://registry.npmjs.org/')
    with urllib.request.urlopen(url,timeout=160) as r: b=r.read()
    assert 'sha512-'+base64.b64encode(hashlib.sha512(b).digest()).decode()==check
    with tarfile.open(fileobj=io.BytesIO(b),mode='r:gz') as t:
        for f in t:
            if not f.isfile() or not f.name.startswith('package/'): continue
            f.name=f.name[8:]
            if single and f.name!=single:continue
            if sub=='pi-coding-agent' and not (f.name.startswith(('dist/','assets/')) or f.name=='package.json'):continue
            t.extract(f,Path('/opt')/sub,filter='data')
    if single:
        target=Path('/opt')/sub/single
        target.chmod(0o755)
        (Path('/usr/local/bin')/sub).symlink_to(target)
    elif sub=='pi-coding-agent':
        Path('/opt/pi-coding-agent/dist/bundle/cli.js').chmod(0o755)
    print('Verified',sub,check[:22],flush=True)
"""
(env / "install_clients.py").write_text(script)
base = "docker.io/library/python@sha256:1e779b7cd34cfa31225685e16e8a09af62eebdc4901ad95e9858c4764338b596"
with OCIRegistryClient(anonymous=True, timeout=160) as c:
    resolved, _, _ = c.resolve_linux_amd64(base)
base = resolved.image
print("Controller base", base)
(env / "Dockerfile").write_text(
    "FROM "
    + base
    + "\nCOPY clients.lock.json /opt/clients.lock.json\nCOPY install_clients.py /opt/install_clients.py\n"
)


def cli(args):
    p = subprocess.run(
        ["openenv", "harbor", "build-images", *map(str, args)],
        text=True,
        capture_output=True,
        check=False,
    )
    if p.returncode:
        error = (p.stderr + " " + p.stdout).replace(os.environ["HF_TOKEN"], "[omitted]")
        print("build-images:", re.sub("https?://[^ ]+[?][^ ]+", "[url]", error[-1250:]))
        raise RuntimeError("OpenEnv image operation failed")
    return p.stdout


cli(
    [
        root,
        "--registry",
        dest,
        "--private",
        "--no-verify-public",
        "--builder",
        "oci-append",
        "--receipts",
        "/tmp/receipts.json",
        "--output-dir",
        "/tmp/pinned",
        "--tag-prefix",
        "atlas-verified-",
    ]
)
cli(["/tmp/pinned", "--verify-only", "--no-verify-public", "--require-digest-pin"])
pins = {
    t.parent.name: tomllib.loads(t.read_text())["environment"]["docker_image"]
    for t in Path("/tmp/pinned").rglob("task.toml")
}
assert pins["grade"] == dest + "@" + shared and pins["controller"].startswith(
    dest + "@sha256:"
)
check()
assert (
    pins["controller"]
    == "cr.hf.co/burtenshaw/traj2env-atlas@sha256:e45babc0f4a3cbebfb5aa09752b07806310b8433f346a312f7ed9818d5bb1307"
)
write("pins.json", pins)
write("receipts.json", json.loads(Path("/tmp/receipts.json").read_text()))
print("Verified", pins)
