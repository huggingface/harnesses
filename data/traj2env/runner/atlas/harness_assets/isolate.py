"""Small child launcher. Restrict access before the JS runtime starts.

Uses kernel-enforced Landlock v6 and libseccomp. It intentionally fails closed
on unsupported systems. The caller passes an empty, per-episode home directory
and loopback TCP ports. The only executable is Node (Pi) or OpenCode itself.
"""

import ctypes as c
import errno
import os
import socket
import sys
from pathlib import Path


class Rules(c.Structure):
    _fields_ = [("fs", c.c_uint64), ("net", c.c_uint64), ("scoped", c.c_uint64)]


class PathRule(c.Structure):
    _pack_ = 1
    _fields_ = [("allowed", c.c_uint64), ("fd", c.c_int)]


class PortRule(c.Structure):
    _fields_ = [("allowed", c.c_uint64), ("port", c.c_uint64)]


class Filter(c.Structure):
    _fields_ = [
        ("arg", c.c_uint),
        ("op", c.c_uint),
        ("a", c.c_uint64),
        ("b", c.c_uint64),
    ]


def check(ret):
    if ret < 0:
        n = c.get_errno()
        raise OSError(n, os.strerror(n))
    return ret


def restrict_sockets():
    # Block datagrams (including DNS), arbitrary raw sockets, and host IPC.
    # Landlock supplies an allowlist of TCP ports in addition to these rules.
    sc = c.CDLL("libseccomp.so.2")
    sc.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(sc.seccomp_init(0x7FFF0000))
    if not ctx.value:
        raise OSError("seccomp_init failed")
    try:
        denied = 0x00050000 | errno.EPERM

        def deny(name, *rules):
            num = sc.seccomp_syscall_resolve_name(name.encode())
            if num >= 0:
                conditions = (Filter * len(rules))(*rules)
                check(
                    sc.seccomp_rule_add_array(ctx, denied, num, len(rules), conditions)
                )

        # AF_INET and AF_INET6 only permit SOCK_STREAM. AF_UNIX socketpair
        # remains available for the runtime's internal pipes.
        for af in (socket.AF_INET, socket.AF_INET6):
            for kind in (socket.SOCK_DGRAM, socket.SOCK_RAW, socket.SOCK_SEQPACKET):
                deny("socket", Filter(0, 4, af, 0), Filter(1, 7, 0xF, kind))
        for af in (socket.AF_PACKET, socket.AF_NETLINK, socket.AF_UNIX):
            deny("socket", Filter(0, 4, af, 0))
        for name in ("ptrace", "process_vm_readv", "process_vm_writev", "pidfd_getfd"):
            deny(name)
        check(sc.seccomp_load(ctx))
    finally:
        sc.seccomp_release(ctx)


def launch(home, ports, exe, *args):
    libc = c.CDLL(None, use_errno=True)
    create, add, restrict = 444, 445, 446
    if check(libc.syscall(create, 0, 0, 1)) < 6:
        raise RuntimeError("Landlock ABI 6 or newer required")
    check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    restrict_sockets()
    # ABI 6 filesystem bits through IOCTL_DEV, both TCP rights, and scoped IPC.
    rules = Rules((1 << 16) - 1, 3, 3)
    fd = check(libc.syscall(create, c.byref(rules), c.sizeof(rules), 0))
    read, read_dir, write, execute = 4, 8, 2, 1

    def allow(path, access):
        if not os.path.exists(path):
            return
        fd_path = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = PathRule(access, fd_path)
            check(libc.syscall(add, fd, 1, c.byref(rule), 0))
        finally:
            os.close(fd_path)

    # All writable files are under the temporary home. Shell binaries,
    # interpreter binaries and compiled programs there cannot be executed.
    allow(home, rules.fs & ~(execute | (1 << 6) | (1 << 11) | (1 << 15)))
    allow(exe, read | execute)
    if Path(exe).name == "node":
        cli = Path(args[0]).resolve()
        if cli.parts[-4:] != ("pi-coding-agent", "dist", "bundle", "cli.js"):
            raise ValueError("unsupported Pi installation")
        allow(cli.parents[2], read | read_dir)
    for path in ("/lib", "/usr/lib", "/lib64", "/usr/lib64", "/usr/share/zoneinfo"):
        allow(path, read | read_dir)
    # The dynamic loader itself requires execute access.
    for path in ("/lib64/ld-linux-x86-64.so.2", "/lib/ld-linux-aarch64.so.1"):
        allow(path, read | execute)
    for path in (
        "/etc/ld.so.cache",
        "/etc/ssl/openssl.cnf",
        "/etc/localtime",
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/dev/urandom",
        "/dev/random",
        "/proc/cpuinfo",
        "/proc/meminfo",
        "/proc/self/status",
        "/proc/self/maps",
        "/proc/self/stat",
    ):
        allow(path, read)
    allow("/dev/null", read | write)
    for port in set(map(int, ports.split(","))):
        if not 0 < port < 65536:
            raise ValueError("invalid port")
        rule = PortRule(2, port)
        check(libc.syscall(add, fd, 2, c.byref(rule), 0))
    check(libc.syscall(restrict, fd, 0))
    os.close(fd)
    os.execv(exe, [exe, *args])


if __name__ == "__main__":
    launch(*sys.argv[1:])
