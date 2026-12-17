"""Build an offline image from the current Debian binaries and pinned pytest.

Run in vm/tmp. Only explicit system binaries, CPython's standard library and
pytest from the clean pydeps directory are placed into the build context.
"""

import io
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

target = Path("base")
target.mkdir(exist_ok=True)
seen = set()


def add(name, src=None, data=None, link=None, mode=0o644):
    name = name.lstrip("/")
    if name in seen:
        return
    seen.add(name)
    entry = tarfile.TarInfo(name)
    entry.uid = entry.gid = 0
    entry.mode = mode
    if link:
        entry.type = tarfile.SYMTYPE
        entry.linkname = link
        image.addfile(entry)
    elif src:
        src = Path(src)
        entry.mode = 0o755 if src.stat().st_mode & 0o111 else 0o644
        entry.size = src.stat().st_size
        with src.open("rb") as f:
            image.addfile(entry, f)
    elif data is not None:
        content = data.encode()
        entry.size = len(content)
        image.addfile(entry, io.BytesIO(content))
    else:
        entry.type = tarfile.DIRTYPE
        image.addfile(entry)


def binary(p, output=None):
    if not p:
        raise ValueError("missing executable")
    add(output or p, src=p)
    libs = subprocess.run(
        ["ldd", p],
        check=False,
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    ).stdout
    for line in libs.splitlines():
        m = re.search(r"(/\S+) \(0x", line)
        if m and m.group(1).startswith(("/lib/", "/lib64/", "/usr/lib/")):
            add(m.group(1), src=m.group(1))


with tarfile.open(target / "rootfs.tar", "w") as image:
    for d in [
        "usr",
        "usr/bin",
        "usr/sbin",
        "usr/local",
        "usr/local/lib",
        "usr/local/bin",
        "etc",
        "var",
        "root",
        "home",
        "opt",
        "proc",
        "sys",
        "dev",
        "run",
        "lib",
        "lib64",
        "var/log",
        "var/tmp",
        "workspace",
        "tmp",
        "etc/default",
    ]:
        add(d, mode=0o1777 if d in ("tmp", "var/tmp") else 0o755)
    add("bin", link="usr/bin")
    add("sbin", link="usr/sbin")
    add(
        "etc/passwd",
        data="root:x:0:0:root:/root:/bin/bash\nnobody:x:65534:65534:nobody:/nonexistent:/bin/false\n",
    )
    add("etc/group", data="root:x:0:\nnogroup:x:65534:\n")
    add("etc/nsswitch.conf", data="passwd: files\ngroup: files\nhosts: files\n")
    add("etc/os-release", src="/etc/os-release")
    add("etc/login.defs", src="/etc/login.defs")
    add("etc/shells", data="/bin/bash\n/bin/sh\n")
    add("etc/shadow", data="root:!:20000:0:99999:7:::\n", mode=0o600)
    add("etc/gshadow", data="root:!::\n", mode=0o600)
    binary("guest/bin/busybox", "usr/bin/busybox")
    for name in [
        "bash",
        "dash",
        "cat",
        "tee",
        "head",
        "tail",
        "printf",
        "grep",
        "sed",
        "cut",
        "env",
        "timeout",
        "uname",
        "id",
        "mkdir",
        "mktemp",
        "git",
        "tmux",
        "find",
        "tar",
        "mv",
        "cp",
        "sort",
        "diff",
        "tr",
        "rm",
        "chmod",
        "chown",
        "ln",
        "dirname",
        "basename",
        "touch",
        "xargs",
        "awk",
        "cmp",
        "sha256sum",
        "wc",
        "date",
        "setsid",
        "setpriv",
        "realpath",
        "readlink",
        "od",
        "stat",
        "ps",
        "pgrep",
        "getent",
        "rsync",
        "dd",
        "flock",
        "paste",
        "sleep",
        "rm",
        "seq",
        "du",
        "chgrp",
        "file",
        "false",
        "true",
        "install",
        "comm",
        "uniq",
        "test",
        "expr",
        "git-upload-pack",
        "patch",
        "ls",
    ]:
        p = shutil.which(name, path="/usr/bin:/bin:/usr/sbin:/sbin")
        if p:
            binary(p, "usr/bin/" + name)
    add("usr/bin/sh", link="dash")
    for name in [
        "kill",
        "echo",
        "rmdir",
        "pwd",
        "yes",
        "sync",
        "ls",
        "nice",
        "which",
        "df",
        "getopt",
        "unzip",
        "hexdump",
        "gzip",
        "zcat",
        "sha1sum",
        "md5sum",
        "tar",
        "readlink",
        "renice",
        "more",
        "shuf",
        "whoami",
        "tac",
    ]:
        add("usr/bin/" + name, link="busybox")
    for name in ("groupadd", "useradd", "runuser", "groupdel", "userdel", "usermod"):
        p = Path("/usr/sbin") / name
        if p.exists():
            binary(p, "usr/sbin/" + name)
    for p in Path("/usr/share/git-core/templates").rglob("*"):
        if p.is_file() and "hooks" not in p.parts:
            add(str(p), src=p)
    pfx = Path(sys.base_prefix)
    binary(pfx / "bin/python3.12", "usr/local/bin/python3.12")
    add("usr/local/bin/python3", link="python3.12")
    add("usr/local/bin/python", link="python3.12")
    add("usr/bin/python3", link="/usr/local/bin/python3")
    add("usr/local/lib/libpython3.12.so.1.0", src=pfx / "lib/libpython3.12.so.1.0")
    for path in sorted((pfx / "lib/python3.12").rglob("*")):
        if path.is_file() and not any(
            part in path.parts
            for part in (
                "__pycache__",
                "site-packages",
                "ensurepip",
                "idlelib",
                "tkinter",
                "turtledemo",
                "test",
            )
        ):
            add("usr/local/" + str(path.relative_to(pfx)), src=path)
    for lib in [
        "libz.so.1",
        "libbz2.so.1.0",
        "liblzma.so.5",
        "libffi.so.8",
        "libsqlite3.so.0",
    ]:
        path = "/lib/x86_64-linux-gnu/" + lib
        if Path(path).is_file():
            add(path, src=path)
    for p in sorted(Path("pydeps").rglob("*")):
        if p.is_file() and not {"__pycache__", "bin"}.intersection(p.parts):
            add(
                "usr/local/lib/python3.12/site-packages/"
                + str(p.relative_to("pydeps")),
                src=p,
            )
    add(
        "usr/local/bin/pytest",
        data='#!/bin/sh\nexec python -m pytest "$@"\n',
        mode=0o755,
    )
    for p in Path("/usr/lib/locale/C.utf8").rglob("*"):
        if p.is_file():
            add(str(p), src=p)
(target / "Dockerfile").write_text(
    'FROM scratch\nADD rootfs.tar /\nENV PATH=/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LANG=C.UTF-8\nRUN python -m pytest --version && git --version && tmux -V\nWORKDIR /workspace\nCMD ["/bin/bash"]\n'
)
