"""Provision and stress isolated Docker guests. Never call the solver or write its ledger."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

POOL = Path("vm/tmp")
GUEST = re.compile(r"vm/tmp/(?:control|solver)[0-9]{2}")
TEMPLATE = "queue--ts-a"


def _env():
    return {
        k: os.environ[k]
        for k in (
            "PATH", "HOME", "LANG", "LC_ALL", "VIRTUAL_ENV", "AM_LOCAL",
            "HF_HUB_DISABLE_TELEMETRY", "PYTHONUNBUFFERED", "ATLAS_VM_VCPUS",
        )
        if k in os.environ
    }


def healthy(guest: str, timeout=6) -> bool:
    """Check the selected daemon with its own client keys, never host Docker."""
    if not GUEST.fullmatch(str(guest)):
        return False
    try:
        check = subprocess.run(
            [
                "bash", "-eu", "-c",
                """source "$1/docker.env"; exec docker version --format '{{.Server.Version}}'""",
                "atlas-health", str(guest),
            ],
            env=_env(),
            capture_output=True,
            timeout=timeout,
        )
        return check.returncode == 0 and bool(check.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def _ports(n):
    # Allocate outside the default ephemeral range. Do not fork N simultaneous
    # bind(0)/close/bind cycles, which can select the same address.
    ports = []
    for port in range(23140, 23340):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
        ports.append(port)
        if len(ports) == n:
            return ports
    raise RuntimeError("Not enough private loopback ports for guest pool")


def _probe(guest, slots, *, warm):
    """Run the exact public test and off-guest archive transfer used by scoring."""
    from atlas.evolution.runtime import BUNDLES, ChildExecution, assert_image, verify

    assert not any(k in os.environ for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
    assert GUEST.fullmatch(guest) and 1 <= slots <= 3
    assert Path(os.environ["TMPDIR"]).resolve() == (Path(guest) / "scratch").resolve()
    assert_image()

    def check(i):
        # A check writes checks.json. Give every simultaneous probe its own path.
        probe = ChildExecution(TEMPLATE, Path(guest) / "smoke" / str(i))
        status, _ = probe.check(probe.starter.files)
        assert status == 1
        return probe.results[-1]["elapsed_s"]

    with ThreadPoolExecutor(max_workers=slots) as pool:
        elapsed = list(pool.map(check, range(slots)))
    print("Public probes", guest, json.dumps(elapsed), flush=True)
    if warm:
        # Docker version/image inspection alone missed previous daemon stalls.
        # Also validate the private 9p mount, artifact transfer and separate verifier.
        task = BUNDLES / TEMPLATE
        expected = [("oracle", task / "solution/solve.sh", 1, 18)]
        if "control" in guest:
            expected.insert(0, ("noop", None, 0, 1))
        for name, script, reward, passed in expected:
            grade = verify(task, script=script)
            assert grade["reward"] == reward and grade["evaluation_status"] == "graded"
            assert (grade["passed_tests"], grade["total_tests"]) == (passed, 18)
            print("Transfer probe", guest, name, passed, 18, grade["elapsed_s"], flush=True)


def _diagnose(guest, log):
    """Summarize failures without copying data, private inputs or full guest logs."""
    serial = Path(guest) / "vm.log"
    raw = serial.read_text(errors="replace")[-20000:] if serial.exists() else ""
    emitted = log.read_text(errors="replace")[-8000:] if log.exists() else ""
    pid_path = Path(guest) / "vm.pid"
    live = False
    if pid_path.exists():
        pid = pid_path.read_text().strip()
        live = pid.isdigit() and Path("/proc", pid).exists()
    needles = ("soft lockup", "out of memory", "stall", "kernel panic",
               "mount failed", "i/o error", "segfault", "fatal", "watchdog")
    return {
        "qemu_live": live,
        "daemon_live": healthy(guest, timeout=4),
        "guest_signals": [t for t in needles if t in raw.lower()],
        "progress": [x for x in ("Booting", "Loading grading image", "offline Docker runtime",
                                "Public probes", "Transfer probe") if x in emitted],
        "errors": re.findall(r"^([a-zA-Z0-9_.]+(?:Error|Expired|Exception)):", emitted, re.M)[-4:],
    }


def _trial(guest, slots, port=None):
    """Run one preflight or a stress round in a fresh process group per guest."""
    if not GUEST.fullmatch(guest):
        raise ValueError(guest)
    warm = port is not None
    env = _env()
    if warm:
        env["ATLAS_VM_PORT"] = str(port)
    command = """
        set -euo pipefail
        if [[ "$3" == warm ]]; then
            . cloud/guest.sh
            start_vm "$1" "$2"
        fi
        source "$2/docker.env"
        exec timeout -k 5 "$5" python -u -m cloud.guest_pool probe "$2" "$4" "$3"
    """
    begin = time.monotonic()
    log = POOL / (Path(guest).name + ".probe.log")
    with log.open("wb") as stream:
        process = subprocess.Popen(
            ["bash", "-c", command, "atlas-guest", Path(guest).name, guest,
             "warm" if warm else "stress", str(slots), "180" if warm else "105"],
            env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            rc = process.wait(timeout=480 if warm else 120)
        except subprocess.TimeoutExpired:
            rc = 124
    result = dict(guest=guest, slots=slots, seconds=round(time.monotonic()-begin, 2), rc=rc)
    if rc or not healthy(guest):
        result["failure"] = _diagnose(guest, log)
        # Reap only this launcher's private group. A stress failure must not
        # terminate an already admitted guest or another subprocess.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    else:
        entries = [line for line in log.read_text(errors="replace").splitlines()
                   if line.startswith("Public probes ")]
        assert len(entries) == 1
        result["public_seconds"] = json.loads(entries[0].split(" ", 3)[-1])
        assert len(result["public_seconds"]) == slots
    return result


def _wave(requests, *, label):
    start = time.monotonic()
    results = []
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        jobs = {pool.submit(_trial, *args): args for args in requests}
        for job in as_completed(jobs):
            row = job.result()
            results.append(row)
            if "failure" in row or label == "warm":
                print("Guest probe", json.dumps(row), flush=True)
    timings = [t for r in results for t in r.get("public_seconds", [])]
    summary = dict(
        phase=label, seconds=round(time.monotonic()-start, 2),
        requested=sum(r["slots"] for r in results), completed=len(timings),
        failed_guests=[r["guest"] for r in results if "failure" in r],
        median_s=round(statistics.median(timings), 2) if timings else None,
        max_s=max(timings, default=None),
    )
    print("Guest summary", json.dumps(summary), flush=True)
    return sorted(r["guest"] for r in results if "failure" not in r)


def boot():
    solvers = int(os.getenv("ATLAS_SOLVER_VMS", "12"))
    controls = int(os.getenv("ATLAS_CONTROL_VMS", "3"))
    if not (1 <= solvers <= 12 and 1 <= controls <= 6):
        raise ValueError("Invalid guest count")
    guests = [(f"vm/tmp/{role}{i:02}", slots)
              for role, count, slots in (("solver", solvers, 3), ("control", controls, 2))
              for i in range(1, count+1)]
    if any(Path(g).exists() for g, _ in guests):
        raise FileExistsError("Guest pool needs an unused working directory")
    subprocess.run(["bash", "vm/launch.sh", "prepare"], env=_env(), check=True)
    print("Starting pool", solvers, "solver guests and", controls, "control guests with",
          os.getenv("ATLAS_VM_VCPUS", "2"), "vCPUs each", flush=True)
    ports = _ports(len(guests))
    ready = _wave([(g, n, p) for (g, n), p in zip(guests, ports, strict=True)], label="warm")
    lines = []
    for role in ["solver", "control"]:
        names = [guest for guest in ready if Path(guest).name.startswith(role)]
        if not names:
            raise RuntimeError(f"No {role} guests passed preflight")
        lines.append(f"export ATLAS_{role.upper()}_GUESTS='{' '.join(names)}'")
    (POOL / "pool.env").write_text("\n".join(lines)+"\n")
    print("Guest pool verified", *lines, sep="\n", flush=True)


def distribute(guests, count):
    if not guests or count < 1 or count > 3*len(guests) or len(set(guests)) != len(guests):
        raise ValueError("Invalid stress target")
    q, residue = divmod(count, len(guests))
    return [(g, q + int(i < residue)) for i, g in enumerate(guests) if q or i < residue]


def stress():
    guests = os.environ["ATLAS_SOLVER_GUESTS"].split()
    control_guests = os.environ["ATLAS_CONTROL_GUESTS"].split()
    for target in sorted({min(n, len(guests)*3) for n in (12,18,24,36)}):
        requests = distribute(guests, target)
        passing = _wave(requests, label=f"stress-{target}")
        if len(passing) != len(requests):
            raise RuntimeError("Stress failure, investigate affected guests before scaling")
    if not all(healthy(g) for g in guests+control_guests):
        raise RuntimeError("Guest stopped responding after stress")
    print("Verified guest stress", len(guests)*3, "slots,", len(control_guests), "control guests")


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        _probe(sys.argv[2], int(sys.argv[3]), warm=sys.argv[4] == "warm")
    elif sys.argv[1] == "boot":
        boot()
    elif sys.argv[1] == "stress":
        stress()
    else:
        raise SystemExit(2)
