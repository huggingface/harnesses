"""Verified blind review service for this experiment, bound to loopback."""

from __future__ import annotations

import hashlib
import os
import secrets
import socket
import tarfile
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download

from atlas.evolution.judge_model import (
    REVIEWER,
    WEIGHTS_FILE,
    WEIGHTS_REPO,
    WEIGHTS_REV,
    WEIGHTS_SHA,
)

BIN = "https://github.com/ggml-org/llama.cpp/releases/download/b13340/llama-b13340-bin-ubuntu-x64.tar.gz"
BIN_HASH = "d273c08b556f231d68ff9f7b971b0f69cfd359fd9ee841dd823ed82958615a81"


def server_options(model, port, *, slots=1, gpu=False):
    """Use exactly the same per-slot context, thinking and cache policy."""
    return [
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--api-key-file",
        "local.key",
        "--no-webui",
        "-m",
        str(model),
        "-a",
        REVIEWER,
        "-c",
        str(65536 * slots),
        "--parallel",
        str(slots),
        "-t",
        "12",
        "-tb",
        "16",
        "-ngl",
        "all" if gpu else "0",
        "--reasoning",
        "on",
        "--reasoning-budget",
        "2048",
        "--cache-ram",
        "512",
        "--no-warmup",
    ]


def main(*, cuda=None, slots=1):
    os.umask(0o077)
    for k in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]:
        os.environ.pop(k, None)
    p = Path(
        os.environ.get("ATLAS_REVIEW_PATH", Path(os.environ["AM_LOCAL"]) / "review")
    ).resolve()
    p.mkdir(exist_ok=True, parents=True)
    os.chdir(p)
    model = Path(
        hf_hub_download(
            WEIGHTS_REPO,
            WEIGHTS_FILE,
            revision=WEIGHTS_REV,
            token=False,
            cache_dir=p / "cache",
        )
    ).resolve()
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS_SHA:
            raise ValueError("Invalid model checksum")
    gpu = cuda is not None
    if gpu:
        prefix, env = cuda
    else:
        data = p / "llama.tar.gz"
        if not data.is_file():
            r = httpx.get(BIN, follow_redirects=True, timeout=120)
            if r.status_code != 200:
                raise ValueError(r.status_code)
            data.write_bytes(r.content)
        if hashlib.sha256(data.read_bytes()).hexdigest() != BIN_HASH:
            raise ValueError("Invalid program checksum")
        with tarfile.open(data, "r:gz") as tf:
            tf.extractall(p / "llama", filter="data")
        server = next((p / "llama").rglob("llama-server"))
        prefix = [str(server)]
        env = {
            "HOME": str(p),
            "PATH": "/usr/bin:/bin",
            "LD_LIBRARY_PATH": str(server.parent),
        }
    (p / "local.key").write_text(secrets.token_hex(32) + "\n")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
        (p / "port").write_text(port)
    (p / "pid").write_text(str(os.getpid()))
    opts = server_options(model, port, slots=slots, gpu=gpu)
    if gpu:
        opts += ["--fit", "off", "--cont-batching", "--metrics", "--no-kv-unified"]
        # b13340 maps the low-level model placement INFO events to TRACE (4).
        # Preserve these in the private job-local log for offload verification.
        opts += ["--log-verbosity", "4", "--log-colors", "off"]
        for i in range(slots):
            slot = p / f"slot-{i}"
            slot.mkdir(mode=0o700)
            for name in ("local.key", "port"):
                (slot / name).symlink_to(p / name)
    os.execve(prefix[0], [*prefix, *opts], env)


if __name__ == "__main__":
    main()
