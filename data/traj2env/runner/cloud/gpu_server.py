"""Pinned CUDA 12.8 build and runtime from the same llama.cpp b13340 release."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from tools.tasksmith_reviewer import BIN, main

SLOTS = 6
SUFFIX = "llama-b13340-bin-ubuntu-cuda-12.8-x64.tar.gz"
# The controller uses Debian bookworm. The CUDA release was linked against
# glibc >= 2.38 and GLIBCXX_3.4.32. Extract, never install, a private trixie
# runtime so these libraries cannot change the solver or grading environment.
DEBS = {
    "glibc/libc6_2.41-12+deb13u5_amd64.deb": "b59b0625cd1a791375d40dab23a4d5d3d0641e3d0a773501becdc3725b7f99cf",
    "gcc-14/libgcc-s1_14.2.0-19_amd64.deb": "3c71917b490d1a17aed43196a2787a256ecf060526cdb20216a74bedc061b150",
    "gcc-14/libgomp1_14.2.0-19_amd64.deb": "72b7a1a33c48f3195efeb044111b34ae684b1e640bb6495c832443b798601cd5",
    "gcc-14/libstdc++6_14.2.0-19_amd64.deb": "ab1fa05837aa7a92aae748fd07a18a35f7d18bb4a71c4724fe2bbf0e32089de0",
}
ARCHIVES = {
    **DEBS,
    SUFFIX: "b45c8ff407b646d7fcdddc3ca813dc1052cb01823b1809564305e1ec557528a0",
    "cudart-"
    + SUFFIX: "bae599e551c4ee9ee9a26635b43ba6d7ad27ea2daa842fb76517876886006177",
}


def fetch(name, root):
    dest = root / Path(name).name
    url = (
        "https://deb.debian.org/debian/pool/main/g/"
        if name in DEBS
        else BIN.rsplit("/", 1)[0] + "/"
    ) + name
    for attempt in range(3):
        try:
            sha = hashlib.sha256()
            with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"CUDA download status {r.status_code}")
                with dest.open("wb") as out:
                    for part in r.iter_bytes(chunk_size=1024**2):
                        sha.update(part)
                        out.write(part)
            break
        except (httpx.TransportError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if sha.hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Invalid CUDA checksum for {name}")
    if name not in DEBS:
        with tarfile.open(dest, "r:gz") as tf:
            tf.extractall(root / "cuda", filter="data")
        dest.unlink()


def launch():
    directory = Path(os.environ["ATLAS_REVIEW_PATH"]).resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chdir(directory)
    with ThreadPoolExecutor(max_workers=len(ARCHIVES)) as pool:
        downloads = [pool.submit(fetch, name, directory) for name in ARCHIVES]
        for job in downloads:
            job.result()
    for deb in DEBS:
        path = directory / Path(deb).name
        subprocess.run(["dpkg-deb", "-x", path, directory / "runtime"], check=True)
        path.unlink()
    lib = directory / "runtime/usr/lib/x86_64-linux-gnu"
    (server,) = (directory / "cuda").rglob("llama-server")
    (runtime,) = (directory / "cuda").rglob("libcudart.so.12")
    # Keep /proc/self/exe alongside GGML backends when invoking the new loader.
    loader = server.parent / "ld-linux-x86-64.so.2"
    shutil.copy2(lib / loader.name, loader)
    env = {
        "HOME": str(directory),
        "PATH": "/usr/bin:/bin",
        "LD_LIBRARY_PATH": ":".join(
            [
                str(lib),
                str(server.parent),
                str(runtime.parent),
                "/usr/local/nvidia/lib64",
                "/usr/local/nvidia/lib",
                "/usr/lib/x86_64-linux-gnu",
            ]
        ),
    }
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    prefix = [str(loader), str(server)]
    test = subprocess.run(
        [*prefix, "--list-devices"],
        env=env,
        text=True,
        timeout=90,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if test.returncode != 0 or "CUDA0:" not in test.stdout:
        print(test.stdout[-1500:], flush=True)
        raise RuntimeError(
            f"CUDA binary preflight failed before model download (exit {test.returncode})"
        )
    print("CUDA binary verified before model download", flush=True)
    main(cuda=(prefix, env), slots=SLOTS)


if __name__ == "__main__":
    launch()
