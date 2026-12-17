"""Reproduce the selected UltraCyber solutions as Atlas-style ATIF 1.7 repair replays."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from harbor.models.trajectories.trajectory import Trajectory

PROJECT = Path("runs/ultra-cyber/ws3-complexify")
IMAGE = "python:3.12-bookworm"
INSTALL = "pip install --quiet --disable-pip-version-check --root-user-action=ignore pytest==8.4.2"
CHECK = "python -m pytest -v --no-header --tb=no -rN -p no:cacheprovider tests/test_outputs.py"
OUTPUT_RULE = (
    "\n\nCRITICAL OUTPUT RULE: Begin line 1 of your response IMMEDIATELY with "
    "`<<<FILE: ...>>>` (emit ZERO prose, ZERO analysis, and ZERO scratchpad text "
    "outside `<<<FILE: path>>> ... <<<END_FILE>>>` blocks)."
)
SELECTION = {
    "cyber-airflow-pr-71279-ts-g1": "Mask leaves in nested JSON previews without modifying the input.",
    "cyber-track-a-14c9b529-ts-g1": "Bound message history per chat room while preserving valid messages.",
    "cyber-fixed-iceberg-4520-ts-g1": "Reconcile a catalog commit with refreshed table snapshots after an error.",
    "cyber-fixed-logfire-903-ts-g1": "Apply the telemetry redaction policy to a copy of the diagnostic record.",
    "cyber-fixed-moto-3924-ts-g1": "Evaluate queue retention against supplied observation times.",
    "cyber-track-a-pkg-2e77a38b-ts-g1": "Enforce customer cache limits and consistent validation across entry points.",
}
BLOCK = re.compile(r"<<<FILE: (app/[a-z_]+\.py)>>>\n(.*?)<<<END_FILE>>>", re.S)
PROBE_BLOCK = re.compile(
    r"^cat <<'(EOF_UC_\d+_\d+)' > /workspace/(app/[a-z_]+\.py)\n(.*?)^\1$",
    re.S | re.M,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source(root, key):
    """Match the recorded blind solver input and file writes to the final checked bundle."""
    project = root / PROJECT
    bundle = project / "bundles" / key
    path = project / "trajectories" / f"{key}.jsonl"
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    records = [json.loads(line) for line in lines]
    solvers = [
        (i, r) for i, r in enumerate(records, 1) if r["stage"] == "blind_valid_alternative_solver"
    ]
    if not solvers:
        raise ValueError(f"{key}: no recorded solver response")
    line, solver = solvers[-1]
    result = records[-1]
    if (
        solver["finish_reason"] != "stop"
        or result["stage"] != "hf_sandbox_valid_alt_probe"
        or result["actual_reward"] != 1
        or not result["passed"]
        or result["failed_tests"]
    ):
        raise ValueError(f"{key}: incomplete solution or unsuccessful recorded control")
    prompt = (bundle / "instruction.md").read_text()
    env = bundle / "environment"
    files = {}
    blocks = []
    for p in sorted(env.rglob("*")):
        if p.is_symlink():
            raise ValueError("Unexpected symlink in input")
        if not p.is_file():
            continue
        name = p.relative_to(env).as_posix()
        if not re.fullmatch(r"(?:app/[a-z_]+\.py|context/[a-z_]+\.(?:md|log|json))", name):
            raise ValueError(f"Unexpected starter path {name}")
        files[name] = p.read_text()
        blocks.append(f"### /workspace/{name}\n```\n{files[name].rstrip()}\n```")
    expected = f"## instruction.md\n```markdown\n{prompt}\n```\n\n## Starter `/workspace/` Files\n"
    expected += "\n\n".join(blocks) + OUTPUT_RULE
    if solver["messages"][-1] != {"role": "user", "content": expected}:
        raise ValueError(f"{key}: recorded solver inputs differ from the final bundle")
    response = solver["response"]
    writes = BLOCK.findall(response)
    if not writes or BLOCK.sub("", response).strip() or len(dict(writes)) != len(writes):
        raise ValueError(f"{key}: unsupported solution format")
    probe = (bundle / "probes/valid_alternative.sh").read_text()
    probe_files = [(name, body) for _, name, body in PROBE_BLOCK.findall(probe)]
    if sorted(dict(writes)) != sorted(name for name, _ in probe_files):
        raise ValueError(f"{key}: probe and recorded solution cover different files")
    # Two probes append a comment to the response. Replay the solver's exact bytes.
    for name, body in writes:
        if name not in files or dict(probe_files)[name] not in (
            body,
            body + "# Independent blind verification implementation\n",
        ):
            raise ValueError(f"{key}: recorded solution differs from the verified probe")
    tests = (bundle / "tests/test_outputs.py").read_text()
    metadata = {
        "source_example": path.relative_to(root).as_posix(),
        "source_sha256": digest(raw),
        "source_line": line,
        "source_line_sha256": digest(lines[line - 1]),
        "source_stage": solver["stage"],
        "source_model": solver["model"],
        "source_timestamp": solver["ts"],
        "source_response_sha256": digest(response.encode()),
        "source_control_line": len(records),
        "source_control": result["stage"],
        "source_reward": result["actual_reward"],
        "source_tests": result["executed_tests"],
        "checks_sha256": digest(tests.encode()),
        "changed_files": [n for n, body in writes if files[n] != body],
    }
    if len(metadata["changed_files"]) < 2:
        raise ValueError("Expected a multi-file repair")
    return prompt, files, tests, writes, metadata


def record(root, key, destination):
    prompt, files, tests, writes, meta = source(root, key)
    steps = [
        {
            "step_id": 1,
            "source": "user",
            "message": f"{SELECTION[key]} Follow /workspace/README.md and /workspace/context/.",
            "extra": {"origin": "Replay summary of the original project instruction"},
        }
    ]

    def event(name, args, output, origin, code=None):
        i = len(steps) + 1
        call = f"replay_{i}"
        result = {"source_call_id": call, "content": output}
        if code is not None:
            result["extra"] = {"exit_code": code, "is_error": code != 0}
        steps.append(
            {
                "step_id": i,
                "source": "agent",
                "message": "",
                "llm_call_count": 0,
                "timestamp": datetime.now(UTC).isoformat(),
                "extra": {"origin": origin},
                "tool_calls": [{"tool_call_id": call, "function_name": name, "arguments": args}],
                "observation": {"results": [result]},
            }
        )

    def run(command, flags, expected):
        p = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--memory=768m",
                "--pids-limit=96",
                "--cpus=1",
                "--workdir=/workspace",
                *flags,
                IMAGE,
                *shlex.split(command),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=150,
        )
        if p.returncode != expected:
            raise RuntimeError(
                f"{key}: unexpected exit {p.returncode} in {command}: {p.stdout[-320:]}"
            )
        event("bash", {"command": command}, p.stdout, "Docker replay", p.returncode)
        return p.stdout

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve() / "workspace"
        deps = work.parent / "deps"
        work.mkdir()
        deps.mkdir()
        run(INSTALL, ["-e", "PIP_TARGET=/deps", "-v", f"{deps}:/deps"], 0)
        offline = [
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs=/tmp",
            "-e",
            "PYTHONPATH=/deps",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-v",
            f"{deps}:/deps:ro",
            "-v",
            f"{work}:/workspace:ro",
        ]
        for name, data in {"README.md": prompt, **files, "tests/test_outputs.py": tests}.items():
            f = work / name
            f.parent.mkdir(exist_ok=True, parents=True)
            f.write_text(data)
            numbered = "".join(f"{n}\t{t}" for n, t in enumerate(f.read_text().splitlines(True), 1))
            source_type = (
                "Project tests added during replay"
                if name.startswith("tests/")
                else "Recorded solver input"
            )
            event("read", {"path": "/workspace/" + name}, numbered, source_type)

        def test(expected):
            stdout = run(CHECK, offline, expected)
            cases = re.findall(r"^tests/test_outputs\.py::(\S+) +(PASSED|FAILED)\b", stdout, re.M)
            if len(cases) != meta["source_tests"] or len(dict(cases)) != len(cases):
                raise ValueError(f"{key}: incomplete test collection ({len(cases)})")
            return dict(cases)

        before = test(1)
        for name, body in writes:
            if files[name] == body:
                continue
            (work / name).write_text(body)
            event(
                "write",
                {"path": "/workspace/" + name, "content": body},
                f"Wrote {len(body.encode())} bytes to /workspace/{name}",
                "File block from the recorded final solver response applied during replay",
            )
        after = test(0)
        if (
            before.keys() != after.keys()
            or "FAILED" not in before.values()
            or set(after.values()) != {"PASSED"}
        ):
            raise ValueError("Expected the same failing test suite to pass after repair")
        meta["starter_passed"] = list(before.values()).count("PASSED")
        meta["repaired_passed"] = len(after)
    data = {
        "schema_version": "ATIF-v1.7",
        "session_id": key,
        "agent": {"name": "ultracyber-replay", "version": "1"},
        "notes": (
            "Derived from a single recorded UltraCyber solver response to a multi-file task. "
            "The model received the instruction and starter files together. The replay reads those "
            "files, adds the project tests, runs them, applies the changed file blocks and reruns "
            "the tests. All tools, timestamps and observations describe this replay."
        ),
        "extra": {
            "cwd": "/workspace",
            "source_ref": f"trajectories/{key}.json",
            "image": IMAGE,
            **meta,
        },
        "steps": steps,
    }
    Trajectory.model_validate(data)
    path = destination / f"{key}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(key, len(steps), meta["starter_passed"], meta["repaired_passed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project", type=Path, help="Local checkout containing the recorded UltraCyber runs"
    )
    parser.add_argument("destination", type=Path, help="Fresh directory for the new trajectories")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(record, args.project, k, args.destination) for k in SELECTION]
        errors = [exc for f in futures if (exc := f.exception())]
        if errors:
            raise ExceptionGroup("Trajectory validation failed", errors)


if __name__ == "__main__":
    main()
