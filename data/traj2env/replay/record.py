"""Record a new ATIF repair replay from the two file snapshots in the Atlas demonstration."""

import hashlib
import json
import shlex
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from harbor.models.trajectories.trajectory import Trajectory

SOURCE = Path("examples/atlas-demo.json")
CHECKS = Path("replay/checks.py")
OUTPUT = Path("trajectories/uc6-template-atlas.json")
IMAGE = "python:3.12-bookworm"
INSTALL = "pip install --quiet --disable-pip-version-check --root-user-action=ignore pytest==8.4.2"
CHECK = "python -m pytest -v --no-header --tb=no -rN -p no:cacheprovider test_app.py"


def record(work: Path) -> dict:
    source = json.loads(SOURCE.read_text())
    messages = source["messages"]
    read, write = [messages[i]["tool_calls"][0] for i in (1, 3)]
    for call, reply, name in [(read, messages[2], "read"), (write, messages[4], "write")]:
        if (
            call["id"] != reply["tool_call_id"]
            or call["function"]["name"] != name
            or call["function"]["arguments"]["path"] != "/app/app.py"
        ):
            raise ValueError(f"Unexpected {name} call in Atlas demonstration")

    project = work / "app"
    deps = work / "deps"
    project.mkdir()
    deps.mkdir()
    (project / "app.py").write_text(messages[2]["content"])
    (project / "test_app.py").write_bytes(CHECKS.read_bytes())
    (project / "README.md").write_text(messages[0]["content"] + "\n")
    # The repair emitter clips each user request to 500 characters. Keep the full
    # original contract in the workspace and give the replay a short task prompt.
    steps = [
        {
            "step_id": 1,
            "source": "user",
            "message": (
                "Repair render_card_template in /app/app.py using the requirements in /app/README.md. "
                "Keep its signature, card HTML and TemplateSecurityError. Substitute flat {{key}} "
                "placeholders, escape text and attributes, and validate links."
            ),
            "extra": {"origin": "replay summary of the original request"},
        }
    ]

    def event(name, args, output, origin, *, code=None):
        i = len(steps) + 1
        call_id = f"replay_{i}"
        result = {"source_call_id": call_id, "content": output}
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
                "tool_calls": [{"tool_call_id": call_id, "function_name": name, "arguments": args}],
                "observation": {"results": [result]},
            }
        )

    def run(command, flags, expected):
        result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--memory=1g",
                "--workdir=/app",
                *flags,
                IMAGE,
                *shlex.split(command),
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
        print(result.stdout.strip() or f"{command} exited {result.returncode}")
        if result.returncode != expected:
            raise RuntimeError(f"Expected exit {expected}, got {result.returncode} for {command}")
        event("bash", {"command": command}, result.stdout, "Docker replay", code=result.returncode)

    # Only the dependency installation has network access. No trace files are mounted then.
    run(INSTALL, ["-e", "PIP_TARGET=/deps", "-v", f"{deps}:/deps"], 0)
    for filename, origin in [
        ("README.md", "original prompt"),
        ("app.py", "original read result"),
        ("test_app.py", "new contract tests"),
    ]:
        # Repo2RLEnv recognizes a complete read by its line-number prefixes.
        contents = (project / filename).read_text()
        numbered = "".join(f"{n}\t{line}" for n, line in enumerate(contents.splitlines(True), 1))
        event("read", {"path": f"/app/{filename}"}, numbered, origin)

    offline = [
        "--network=none",
        "--read-only",
        "--tmpfs=/tmp",
        "-e",
        "PYTHONPATH=/deps",
        "-v",
        f"{project}:/app:ro",
        "-v",
        f"{deps}:/deps:ro",
    ]
    run(CHECK, offline, 1)
    replacement = write["function"]["arguments"]
    (project / "app.py").write_text(replacement["content"])
    event(
        "write", replacement, messages[4]["content"], "original scripted write and acknowledgement"
    )
    run(CHECK, offline, 0)

    return {
        "schema_version": "ATIF-v1.7",
        "session_id": source["task_id"],
        "agent": {"name": "atlas-replay", "version": "1"},
        "notes": (
            "Derived replay of a scripted UltraCyber demonstration. The original only checked "
            "compilation and import. The timestamps, setup and pytest runs are from this replay."
        ),
        "extra": {
            "cwd": "/app",
            "source_ref": str(OUTPUT),
            "source_example": str(SOURCE),
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "checks_sha256": hashlib.sha256(CHECKS.read_bytes()).hexdigest(),
            "image": IMAGE,
        },
        "steps": steps,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        replay = record(Path(tmp).resolve())
    Trajectory.model_validate(replay)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(replay, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {OUTPUT}")
