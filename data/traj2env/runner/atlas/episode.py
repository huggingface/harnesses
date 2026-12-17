"""An OpenEnv project editor with an ATIF-v1.7 tool and observation record.

Only the injected check and grader callbacks run code. They receive snapshots of
the in-memory project. The editor never opens a path supplied by an agent.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import PurePosixPath
from threading import RLock
from typing import Literal
from uuid import uuid4

from harbor.models.trajectories.trajectory import Trajectory as HarborTrajectory
from openenv.core.env_server import Action, Environment, Observation, State

PYTEST_SETUP = "pip install --quiet --disable-pip-version-check --root-user-action=ignore pytest==8.4.2"
MAX_FILE_BYTES = 256 * 1024


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def checked_name(name: str) -> str:
    """Require a canonical relative path from a project manifest."""
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or str(path) != name
        or not re.fullmatch(r"[A-Za-z0-9_./+@=-]{1,240}", name)
        or any(
            p in {".git", ".venv", "__pycache__", "node_modules"} for p in path.parts
        )
    ):
        raise ValueError("Invalid project path")
    return name


@dataclass(frozen=True)
class Starter:
    prompt: str
    root: str
    command: str
    files: dict[str, str]
    protected: frozenset[str]
    editable: frozenset[str]

    def __post_init__(self) -> None:
        root = PurePosixPath(self.root)
        if (
            not re.fullmatch(r"/[A-Za-z0-9_./-]{1,160}", self.root)
            or ".." in root.parts
            or str(root) != self.root
            or self.root.startswith("//")
        ):
            raise ValueError("Invalid project root")
        if not self.command.strip() or "\x00" in self.command or "\n" in self.command:
            raise ValueError("Invalid project check")
        if (
            not self.files
            or not (set(self.protected) | set(self.editable)) <= self.files.keys()
        ):
            raise ValueError("Missing starter file")
        if set(self.protected).intersection(self.editable):
            raise ValueError("A file cannot be both editable and protected")
        for name, text in self.files.items():
            checked_name(name)
            if not isinstance(text, str) or "\x00" in text:
                raise ValueError("Starter files must be text")
        object.__setattr__(self, "files", dict(self.files))
        object.__setattr__(self, "editable", frozenset(self.editable))
        object.__setattr__(self, "protected", frozenset(self.protected))

    @property
    def fingerprint(self) -> str:
        """Identity of the runnable starting point, independent of the solution."""
        canonical = json.dumps(
            [self.root, self.command, self.files],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def instruction(self) -> str:
        manifest = "\n".join(
            f"- {p} ({'editable' if p in self.editable else 'read only'})"
            for p in sorted(self.files)
        )
        return (
            f"{self.prompt.strip()}\n\nProject files under {self.root}\n{manifest}\n\n"
            "Use the project tool for all actions. Use op=read with a relative path to inspect a file. "
            "Use op=edit with path, old and content to replace one exact occurrence, or op=write "
            "with path and content to replace an entire editable file. "
            "Use op=test to run the project check. When finished, use op=submit."
        )


class ProjectAction(Action):
    op: Literal["list", "read", "write", "edit", "test", "submit"]
    path: str | None = None
    content: str | None = None
    old: str | None = None


class Feedback(Observation):
    output: str
    ok: bool = True


Check = Callable[[dict[str, str]], tuple[int, str]]
Grade = Callable[[dict[str, str]], float]


class RepairEnv(Environment[ProjectAction, Feedback, State]):
    """One editable source snapshot at a time, with independent terminal grading."""

    def __init__(
        self,
        starter: Starter,
        agent: dict,
        run_check: Check,
        grade: Grade,
        max_steps: int = 60,
    ) -> None:
        super().__init__()
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.starter = starter
        self.agent = {
            k: agent[k] for k in ("name", "version", "model_name") if k in agent
        }
        self.agent.setdefault("version", "unknown")
        self.run_check = run_check
        self.grade = grade
        self.max_steps = max_steps
        self._lock = RLock()
        self._state = State()
        self._files: dict[str, str] = {}
        self._events: list[dict] = []
        self.done = True
        self.reward: float | None = None
        self.final_output = ""

    @property
    def state(self) -> State:
        with self._lock:
            return self._state.model_copy(deep=True, update={"done": self.done})

    @property
    def files(self) -> dict[str, str]:
        with self._lock:
            return dict(self._files)

    def _record(
        self,
        name: str,
        args: dict,
        output: str,
        *,
        origin: str,
        ok: bool = True,
        action: ProjectAction | None = None,
        **details,
    ) -> None:
        idx = len(self._events) + 1
        call_id = f"project-{idx}"
        extra = {"origin": origin, **details}
        if action is not None:
            extra["action"] = action.model_dump(exclude={"metadata"}, exclude_none=True)
            # Calls such as list, submit and rejected edits carry the original
            # project action in the arguments so a scanner can audit it too.
            if not args:
                args = extra["action"]
        self._events.append(
            {
                "step_id": idx,
                "timestamp": _now(),
                "source": "agent",
                "message": "",
                # This transcript covers tool dispatches. The harness owns LLM accounting.
                **({"llm_call_count": 0} if action is None else {}),
                "tool_calls": [
                    {
                        "tool_call_id": call_id,
                        "function_name": name,
                        "arguments": args,
                    }
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": call_id,
                            "content": output,
                            "extra": {"is_error": not ok},
                        }
                    ]
                },
                "extra": extra,
            }
        )

    def _snapshot(self) -> None:
        if re.search(r"\bpytest\b", self.starter.command):
            # The reconstructor discovers setup through successful Bash records.
            # This is a build recipe. An empty observation and explicit provenance
            # distinguish preinstallation from a shell invocation during the episode.
            self._record(
                "Bash",
                {"command": PYTEST_SETUP, "workdir": self.starter.root},
                "",
                origin="environment_provisioning",
                command_executed=False,
                preinstalled="pytest==8.4.2",
            )
        for name, content in sorted(self._files.items()):
            numbered = "\n".join(
                f"{n}\t{line}" for n, line in enumerate(content.split("\n"), start=1)
            )
            self._record(
                "Read", {"file_path": name}, numbered, origin="environment_snapshot"
            )
            # Repo2RLEnv deliberately ignores Read responses containing this marker,
            # even when the word is literal source text. Record the initial contents
            # as an explicit provisioning write in that case.
            if "truncated" in content:
                self._record(
                    "Write",
                    {"file_path": name, "content": content},
                    "",
                    origin="environment_snapshot",
                    command_executed=False,
                )

    def _check(
        self, origin: str, action: ProjectAction | None = None
    ) -> tuple[int, str]:
        rc, output = self.run_check(self.files)
        if type(rc) is not int or not isinstance(output, str):
            raise RuntimeError("Invalid project check result")
        text = f"Exit code: {rc}\nOutput:\n{output}"
        self._record(
            "Bash",
            {"command": self.starter.command, "workdir": self.starter.root},
            text,
            origin=origin,
            ok=rc == 0,
            action=action,
            exit_code=rc,
        )
        # A broken import or no collected tests is actionable when editing Python.
        # Timeouts, infrastructure failures and pytest internal errors are distinct.
        if rc not in (0, 1, 2, 5):
            raise RuntimeError(f"Unexpected project check exit status {rc}")
        return rc, text

    def reset(self, seed=None, episode_id=None, **kwargs) -> Feedback:
        with self._lock:
            self._state = State(episode_id=episode_id or uuid4().hex)
            self._files = dict(self.starter.files)
            self.done, self.reward, self.final_output = True, None, ""
            prompt = self.starter.instruction()
            self._events = [
                {"step_id": 1, "source": "user", "timestamp": _now(), "message": prompt}
            ]
            self._snapshot()
            rc, output = self._check("initial_check")
            if rc == 0:
                raise ValueError("Starter already passes")
            self.done = False
            return Feedback(output=f"{prompt}\n\nInitial check\n{output}")

    def _manifest_path(self, name: str | None) -> str:
        # Only virtual paths referring to an existing manifest entry can resolve.
        if not name:
            raise ValueError("A project path is required")
        name = name.removeprefix(self.starter.root + "/").removeprefix("./")
        name = checked_name(name)
        if name not in self._files:
            raise ValueError("Unknown project file")
        return name

    def _apply(self, action: ProjectAction) -> Feedback:
        args = {"origin": "agent_tool", "action": action}
        if action.op == "test":
            rc, output = self._check("agent_requested_check", action)
            return Feedback(output=output, ok=rc == 0)
        if action.op == "list":
            output = "\n".join(sorted(self._files))
            self._record("list", {}, output, **args)
            return Feedback(output=output)
        try:
            name = self._manifest_path(action.path)
            if action.op == "read":
                text = self._files[name]
                self._record("Read", {"file_path": name}, text, **args)
                return Feedback(output=text)
            if name not in self.starter.editable:
                raise ValueError("Read-only file. Choose an editable project file")
            if action.content is None:
                raise ValueError("Missing content")
            new_text = action.content
            if action.op == "edit":
                previous = self._files[name]
                if (
                    not action.old
                    or action.old not in previous
                    or previous.find(action.old) != previous.rfind(action.old)
                ):
                    raise ValueError("old must match exactly once")
                new_text = previous.replace(action.old, new_text, 1)
            if "\x00" in new_text or len(new_text.encode("utf-8")) > MAX_FILE_BYTES:
                raise ValueError("Invalid source file size or contents")
        except ValueError as exc:
            self._record("rejected_action", {}, str(exc), ok=False, **args)
            return Feedback(output=str(exc), ok=False)
        # Replay full resulting bytes so partial replacements are unambiguous.
        self._files[name] = new_text
        self._record("Write", {"file_path": name, "content": new_text}, "Saved", **args)
        return Feedback(output="Saved")

    def _submit(self) -> Feedback:
        self.done = True
        _, self.final_output = self._check("submission_check")
        reward = self.grade(self.files)
        if not isinstance(reward, (float, int)) or reward not in (0, 1):
            raise RuntimeError("Missing or non-binary verifier result")
        self.reward = float(reward)
        return Feedback(output="Submission recorded", done=True, reward=self.reward)

    def finish(self, reason: str = "harness_exit") -> Feedback:
        """Grade when the harness ends without an explicit project submission."""
        with self._lock:
            if self.done:
                raise RuntimeError("Reset before taking another step")
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", reason):
                raise ValueError("Use a short reason code for the automatic submission")
            self._record(
                "submit",
                {"op": "submit", "trigger": reason},
                "Automatically submitted",
                origin=reason,
            )
            return self._submit()

    def step(self, action: ProjectAction, timeout_s=None, **kwargs) -> Feedback:
        with self._lock:
            if self.done:
                raise RuntimeError("Reset before taking another step")
            self._state.step_count += 1
            if action.op == "submit":
                self._record(
                    "submit", {}, "Submitted", origin="agent_tool", action=action
                )
                return self._submit()
            response = self._apply(action)
            if self._state.step_count >= self.max_steps:
                return self.finish("step_limit")
            return response

    def atif(self) -> dict:
        """Return a Harbor-validated action trace without grader output or reward."""
        with self._lock:
            if not self._events:
                raise RuntimeError("No episode has been started")
            return HarborTrajectory.model_validate(
                {
                    "schema_version": "ATIF-v1.7",
                    "session_id": self._state.episode_id,
                    "agent": self.agent,
                    "steps": self._events,
                    "extra": {
                        "cwd": self.starter.root,
                        "source_ref": self._state.episode_id,
                        "starter_sha256": self.starter.fingerprint,
                        "provenance": (
                            "OpenEnv project tool actions and test observations. "
                            "Step origins identify provisioning, snapshots and automatic checks. "
                            "The initial pip command documents an offline image dependency."
                        ),
                    },
                }
            ).to_json_dict()
