"""Versioned, solution-first authoring for the upstream Tasksmith Track 2 pipeline."""

from __future__ import annotations

import ast
import importlib
import json
import re
import shutil
from pathlib import Path

from tasksmith.gate import scrub_git_and_normalize_mtimes
from tasksmith.seed import compute_bundle_sha256, seed_from_harbor_bundle

from ..convert import starter_for
from ..recover import exact_files
from ..spec import ENVS, RUNS, digest, read, save
from .judge_model import REVIEWER as REVIEWER
from .plan import BASE, FAMILIES, IMAGE, baseline, parent, parse

AUTHOR = "openai/gpt-6"
SEEDS = BASE / "parents"
PUBLIC = "checks/test_public.py"
PROTECTED = "tests/test_outputs.py"
EXTRA = {
    "queue": """The clock conversion and expiry helpers are part of the supported API.
Call app.clock.to_seconds(timestamp_ms) and app.retention.is_valid(retention_seconds, sent_ms, now)
directly as well as through preview. The latter uses the same strict boundary as preview.""",
    "catalog": """The compatibility surface includes app.errors.wrap_refresh_failure(exc),
which returns the typed exception with the documented message, app.changes.added_snapshot_ids(updates),
which returns a set, and app.service.Attempt(table, updates)._attempt_landed(), which returns the
boolean outcome or raises the chained error. These are callable on their own. Only
app.service.AddSnapshotUpdate objects count in this lower-level API. Other classes with a
matching snapshot field are ignored. The offline error reported by Table is OSError('catalog offline').""",
    "telemetry": """A target matches whenever its key is present, even if its list of notes is empty.
Matching always installs the shown value on a fresh record. Only the absence of both target
keys preserves record identity. Collect all notes including duplicates in attributes then
log_body order. A replacement for attributes is a mapping or None. A None attributes
replacement yields an empty attribute map before notes are added. Body replacements can
be any value.""",
}
TOPIC = {
    "queue": "queue retention",
    "catalog": "catalog commit recovery",
    "telemetry": "telemetry redaction",
}


def files(folder):
    return {
        p.relative_to(folder).as_posix(): p.read_text()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def script(writes):
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", "cd /workspace"]
    for path, content in sorted(writes.items()):
        if not re.fullmatch(r"app/[a-z_][a-z_0-9]*\.py", path):
            raise ValueError(path)
        ast.parse(content)
        marker = "ATLAS_" + digest(content)[:32]
        assert marker not in content
        lines.extend([f"cat > '{path}' <<'{marker}'", content.rstrip("\n"), marker])
    return "\n".join(lines) + "\n"


def alternative(seed):
    # An independent recorded baseline repair complements the new alternate stage implementations.
    eid = seed + "--original"
    starter = starter_for(eid)
    for cell in ("pi-qwen", "opencode-inkling", "pi-inkling", "opencode-qwen"):
        d = RUNS / (eid + "--by--" + cell)
        row = read(d / "record.json")
        if row["reward"] != 1:
            continue
        final = exact_files(read(d / "trajectory.json"), starter)
        assert digest(final) == row["final_sha256"]
        changed = {p: s for p, s in final.items() if s != starter.files[p]}
        if not changed or not all(p.startswith("app/") for p in changed):
            continue
        return row["id"], changed
    raise ValueError("No verified independent base repair")


def prepare(seed):
    if seed not in FAMILIES:
        raise ValueError(seed)
    eid = seed + "--original"
    orig = ENVS / eid / "task"
    out = SEEDS / eid
    info = BASE / "seeds" / (seed + ".json")
    if info.exists():
        assert compute_bundle_sha256(out) == read(info)["normalized_sha256"]
        return out
    stats = next(row for row in baseline()["ranked"] if eid in row["environments"])
    env = seed_from_harbor_bundle(
        orig,
        track_hint="track2",
        historical_solved=stats["passed"],
        historical_attempts=stats["trials"],
    )
    ws = out / "environment"
    base = orig / "environment/before"
    shutil.copytree(base, ws, dirs_exist_ok=True)
    assert (ws / PROTECTED).read_bytes() == (
        orig / "tests/protected" / PROTECTED
    ).read_bytes()
    (ws / PUBLIC).parent.mkdir(exist_ok=True)
    (ws / PROTECTED).replace(ws / PUBLIC)
    (ws / "tests").rmdir()
    contract = ws / "context/api_contract.md"
    text = contract.read_text()
    if seed == "telemetry":
        text = text.replace(
            "even for non-empty policies whose targets produce no notes — see semantics below.",
            "only when the policy has no target keys.",
        )
        text = text.replace(
            "may be anything, including \x60None\x60, \x60{}\x60, lists",
            "a mapping or \x60None\x60 for attributes, any value for log_body",
        )
    contract.write_text(
        text.rstrip() + "\n\n## Compatibility requirements\n\n" + EXTRA[seed] + "\n"
    )
    (out / "instruction.md").write_text(
        f"Repair the {TOPIC[seed]} service. See README.md and context/api_contract.md. Keep the documented public API and pass the supplied examples."
    )
    (out / "task.toml").write_text(f'''schema_version = "1.3"
[task]
name = "tasksmith/{eid}"
[metadata]
category = "coding"
license = "private"
split_group_id = "atlas-{seed}"
interaction_profile = "coding"
[environment]
docker_image = "{IMAGE}"
workdir = "/workspace"
[verifier]
environment_mode = "separate"
[[artifacts]]
source = "/workspace"
''')
    (out / "tests").mkdir(exist_ok=True)
    (out / PROTECTED).write_bytes(
        (orig / "environment/before" / PROTECTED).read_bytes()
    )
    (out / "solution").mkdir(exist_ok=True)
    (out / "solution/solve.sh").write_text(script(files(orig / "solution/files")))
    (out / "tests/test.sh").write_text(
        "#!/bin/bash\nset -eu\ncd /workspace\npython -m pytest -q /tests/test_outputs.py\n"
    )
    scrub_git_and_normalize_mtimes(out)
    save(
        info,
        {
            "seed": env.model_dump(mode="json"),
            "stats": stats,
            "source_sha256": compute_bundle_sha256(orig),
            "normalized_sha256": compute_bundle_sha256(out),
            "alternative_base": alternative(seed)[0],
        },
    )
    return out


def additions(seed, history):
    module = importlib.import_module("atlas.evolution." + seed)
    parts = [module.build(history[:i]) for i in range(1, len(history) + 1)]
    for i, stage in enumerate(parts, 1):
        assert set(stage) == {
            "title",
            "summary",
            "contract",
            "stub",
            "reference",
            "alternative",
            "wrong",
            "tests",
            "public",
        }
        assert all(isinstance(v, str) and v.strip() for v in stage.values())
        for k in ("stub", "reference", "alternative", "wrong", "tests", "public"):
            ast.parse(stage[k])
        assert (
            len({stage[x] for x in ("stub", "reference", "alternative", "wrong")}) == 4
        )
        for k, n in (("tests", 5), ("public", 1)):
            names = [
                x.name
                for x in ast.parse(stage[k]).body
                if isinstance(x, ast.FunctionDef) and x.name.startswith("test_")
            ]
            assert len(set(names)) == len(names) >= n and all(
                x.startswith(f"test_s{i}_") for x in names
            ), names
    return parts


INHERITED_INPUTS = {
    "queue": (
        "Each records argument contains stage 1 input tuples (queue, key, sent_ms). "
        "Only policy keys identify known queues. Dispatch uses the ready rows "
        "from the snapshot. A limit can defer a ready row but cannot add a queue to the policy map."
    ),
    "catalog": (
        "An attempts argument always contains the stage 1 input lists "
        "[ticket, old, updates, probes]. Each probe is [fresh, available]. "
        "Preserve the distinction between an attempt and the ticket it belongs to."
    ),
    "telemetry": (
        "An events argument always starts with raw (id, attributes, body, operations) tuples. "
        "Stage 1 projects those events and records policy errors. Stage 2 routes the "
        "resulting three-field records, using the projected attributes and body."
    ),
}


def brief(seed, depth, addition):
    inherited = INHERITED_INPUTS[seed] + " " if depth >= 3 else ""
    return (
        f"The {TOPIC[seed]} service is still incomplete. Repair its original behavior and deliver "
        f"the full {depth}-stage workflow. {addition['summary']} "
        "Keep all previous interfaces working. The numbered stage documents in context define each "
        "module’s inputs, output shape and edge cases. Read those documents together with the "
        f"original API contract and the supplied examples. {inherited}Use the project check to exercise the "
        "public examples as you work. Evaluation also covers other inputs under the same contracts. "
        "Use only the Python standard library. Preserve caller data and avoid dependence on the host "
        "clock or external services. Submit the complete working project, including every stage.\n"
    )


def append_cases(before, new):
    return before.rstrip() + "\n\n\n" + new.strip() + "\n"


class Author:
    """Supply deterministic, versioned Codex-authored file blocks to upstream Track 2."""

    def __init__(self, source: Path, dest: Path, review):
        self.seed, self.history = parse(dest.name)
        self.src, self.dest = source, dest
        assert self.src.name == parent(dest.name)
        self.parts = additions(self.seed, self.history)
        self.depth = len(self.parts)
        self.stage = self.parts[-1]
        self.review = review
        self.calls = []

    def writes(self, mode):
        orig = ENVS / (self.seed + "--original") / "task/solution/files"
        patches = alternative(self.seed)[1] if mode == "alternative" else files(orig)
        for i, p in enumerate(self.parts, 1):
            k = "reference" if mode == "wrong" and i < self.depth else mode
            patches[f"app/stage{i}.py"] = p[k]
        return patches

    def complete_file_blocks(
        self, *, model, stage_label, messages, trajectory, **kwargs
    ):
        assert model == AUTHOR
        self.calls.append(stage_label)
        i = self.depth
        if stage_label == "track2_step1_solution_first":
            assert self.calls == [stage_label]
            out = {
                f"workspace/app/stage{i}.py": self.stage["stub"],
                f"workspace/context/stage_{i}.md": self.stage["contract"],
                "workspace/" + PUBLIC: append_cases(
                    (self.src / "environment" / PUBLIC).read_text(),
                    self.stage["public"],
                ),
                "solution/solve.sh": script(self.writes("reference")),
            }
        elif stage_label == "track2_step3_align_tests_and_spec":
            assert self.calls == ["track2_step1_solution_first", stage_label]
            observed = next(
                json.loads(x)
                for x in reversed(trajectory.path.read_text().splitlines())
                if '"idempotent"' in x
            )
            assert (
                observed["idempotent"]
                and observed["run1_rc"] == observed["run2_rc"] == 0
            )
            assert f"app/stage{i}.py" in observed["created_or_modified_files"]
            out = {
                "instruction.md": brief(self.seed, i, self.stage),
                PROTECTED: append_cases(
                    (self.src / PROTECTED).read_text(), self.stage["tests"]
                ),
                "probes/known_wrong.sh": script(self.writes("wrong")),
                "probes/valid_alternative.sh": script(self.writes("alternative")),
            }
        else:
            raise ValueError("Unexpected authoring step " + stage_label)
        trajectory.log(
            "atlas_authored_stage",
            {
                "author_step": stage_label,
                "input_sha256": digest(messages),
                "files": {k: digest(v) for k, v in out.items()},
            },
        )
        return out

    def complete(self, **kw):
        if kw["stage_label"] != "blind_parity_judge":
            raise ValueError("Unexpected call")
        return self.review.complete(**kw)
