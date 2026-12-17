"""Acquire signed Debian and Docker packages without installing anything systemwide."""

import concurrent.futures
import gzip
import hashlib
import os
import shlex
import subprocess
import urllib.request
from pathlib import Path


def run(*args, **kw):
    return subprocess.run(args, check=True, **kw)


def blob(path, url, sha=None):
    path = Path(path)
    if not path.exists():
        with urllib.request.urlopen(
            url.replace("http://", "https://"), timeout=90
        ) as resp:
            raw = resp.read()
        if sha and sha != hashlib.sha256(raw).hexdigest():
            raise ValueError("checksum mismatch")
        path.write_bytes(raw)
    raw = path.read_bytes()
    if sha and sha != hashlib.sha256(raw).hexdigest():
        raise ValueError("checksum mismatch")
    return raw


def deb(where, package):
    lines = subprocess.check_output(
        ["apt-get", "-o", "Debug::NoLocking=1", "--print-uris", "download", package],
        stderr=subprocess.STDOUT,
        text=True,
    ).splitlines()
    url, name, _size, sha = shlex.split(next(s for s in lines if s.startswith("'http")))
    filename = Path("debs") / name
    blob(filename, url, sha.removeprefix("SHA256:"))
    run("dpkg-deb", "-x", str(filename), where)
    print(package, flush=True)


def get_docker():
    prefix = "https://download.docker.com/linux/debian/"
    blob("docker.asc", prefix + "gpg")
    Path("gpg").mkdir(mode=0o700, exist_ok=True)
    os.environ["GNUPGHOME"] = str(Path("gpg").resolve())
    identity = subprocess.check_output(
        ["gpg", "--batch", "--show-keys", "--with-colons", "docker.asc"], text=True
    )
    assert "9DC858229FC7DD38854AE2D88D81803C0EBFCD88" in identity
    run(
        "gpg", "--batch", "--yes", "-o", "docker-keyring.gpg", "--dearmor", "docker.asc"
    )
    release = blob("InRelease", prefix + "dists/bookworm/InRelease")
    run("gpgv", "--keyring", "./docker-keyring.gpg", "InRelease")
    pkgpath = "stable/binary-amd64/Packages.gz"
    sha = next(
        l.split()[0]
        for l in release.decode().splitlines()
        if l.endswith(" " + pkgpath) and len(l.split()[0]) == 64
    )
    index = gzip.decompress(
        blob("Packages.gz", prefix + "dists/bookworm/" + pkgpath, sha)
    ).decode()
    pkgs = [
        dict(
            row.split(": ", 1)
            for row in sect.splitlines()
            if ": " in row and not row.startswith(" ")
        )
        for sect in index.split("\n\n")
    ]

    def fetch(name):
        choices = [p for p in pkgs if p.get("Package") == name]
        p = choices[0]
        for c in choices[1:]:
            if (
                subprocess.run(
                    ["dpkg", "--compare-versions", c["Version"], "gt", p["Version"]],
                    check=False,
                ).returncode
                == 0
            ):
                p = c
        print(name, p["Version"], flush=True)
        d = Path("debs") / (name + ".deb")
        blob(d, prefix + p["Filename"], p["SHA256"])
        run("dpkg-deb", "-x", str(d), "dockertmp")

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                fetch,
                ["docker-ce", "docker-ce-cli", "containerd.io", "docker-buildx-plugin"],
            )
        )


if __name__ == "__main__":
    for d in ["host", "guest", "dockertmp", "debs", "scratch"]:
        Path(d).mkdir(exist_ok=True)
    host = [
        "qemu-system-x86",
        "qemu-system-common",
        "qemu-system-data",
        "seabios",
        "libslirp0",
        "libcapstone4",
        "libfdt1",
        "libpmem1",
        "librdmacm1",
        "libibverbs1",
        "libvdeplug2",
        "libbpf1",
        "liburing2",
        "libfuse3-3",
        "libaio1",
        "libndctl6",
        "libdaxctl1",
        "libnl-3-200",
        "libnl-route-3-200",
        "libexecs0",
        "kmod",
        "cpio",
        "libkmod2",
    ]
    kernel = next(
        l.split()[1]
        for l in subprocess.check_output(
            ["apt-cache", "show", "linux-image-amd64"], text=True
        ).splitlines()
        if l.startswith("Depends:")
    )
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        jobs = [
            pool.submit(get_docker),
            pool.submit(deb, "guest", "busybox-static"),
            pool.submit(deb, "guest", kernel),
        ] + [pool.submit(deb, "host", pkg) for pkg in host]
        for job in jobs:
            job.result()
