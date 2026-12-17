"""Size future complete blind prompts without generating answers or selecting parents."""

from __future__ import annotations

import itertools
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from tasksmith.gate import run_blind_parity_judge

from atlas.evolution.author import (
    AUTHOR,
    PROTECTED,
    PUBLIC,
    REVIEWER,
    additions,
    append_cases,
    brief,
)
from atlas.evolution.plan import (
    BUNDLES,
    FAMILIES,
    ROUNDS,
    SELECTION,
    child,
    parse,
    results,
)
from atlas.evolution.review import FINAL_AUDIT, PROTOCOL, Review
from atlas.spec import digest, read, save


class Sized(BaseException):
    """Stop before inference and before Tasksmith constructs any review verdict."""


class Context(Review):
    def _request(self, spec, loc, port, headers, protocol, draft_hash=None):
        assert protocol == PROTOCOL and not draft_hash and spec["max_tokens"] == 4096
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}",
            headers=headers,
            trust_env=False,
            timeout=30,
        ) as client:

            def tokens(messages):
                body = (
                    client.post("/apply-template", json={**spec, "messages": messages})
                    .raise_for_status()
                    .json()["prompt"]
                )
                return len(
                    client.post(
                        "/tokenize", json={"content": body, "add_special": True}
                    )
                    .raise_for_status()
                    .json()["tokens"]
                )

            first = tokens(spec["messages"])
            # Include second-pass instructions and leave room for both full 4096
            # token completions, plus 2048 tokens for JSON/template overhead.
            second = tokens(
                [
                    *spec["messages"],
                    {"role": "assistant", "content": "{}"},
                    {"role": "user", "content": FINAL_AUDIT},
                ]
            )
            raise Sized(
                {
                    "candidate": self.bundle.name,
                    "request_sha256": digest(spec),
                    "first_prompt": first,
                    "second_prompt_before_draft": second,
                    "planned_tokens": max(first, second)
                    + 2 * spec["max_tokens"]
                    + 2048,
                }
            )


def measure(base, seed, prefix, sequence):
    history = prefix + "".join(sequence)
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / child(seed, history)
        for sub in ("environment", "tests"):
            shutil.copytree(base / sub, target / sub)
        workspace = target / "environment"
        pieces = additions(seed, history)
        for i, stage in enumerate(pieces[len(prefix) :], len(prefix) + 1):
            (workspace / "app" / f"stage{i}.py").write_text(stage["stub"])
            (workspace / "context" / f"stage_{i}.md").write_text(stage["contract"])
            for p, k in ((target / PROTECTED, "tests"), (workspace / PUBLIC, "public")):
                p.write_text(append_cases(p.read_text(), stage[k]))
        (target / "instruction.md").write_text(brief(seed, len(history), pieces[-1]))
        try:
            result = run_blind_parity_judge(
                target,
                llm_client=Context(target),
                author_model=AUTHOR,
                reviewer_model=REVIEWER,
                fallback_reviewer_model=None,
                trajectory=None,
            )
        except Sized as sized:
            return sized.args[0]
        raise ValueError(f"Unable to assemble {target.name} ({result.verdict})")


def main():
    directory = Path(os.environ["ATLAS_REVIEW_PATH"])
    qualified = read(directory / "qualified.json")
    depth = max(n for n in range(1, ROUNDS) if (SELECTION / f"round-{n}.json").exists())
    frozen = read(SELECTION / f"round-{depth}.json")
    assert frozen == results(depth)
    rows = []
    for family in FAMILIES:
        parent = frozen["selected"][family]
        seed, prefix = parse(parent)
        assert seed == family and len(prefix) == depth
        candidates = [
            measure(BUNDLES / parent, seed, prefix, suffix)
            for n in range(1, ROUNDS - depth + 1)
            for suffix in itertools.product("ab", repeat=n)
        ]
        rows.extend(candidates)
        print(
            "Context sizing",
            family,
            len(candidates),
            "possible children",
            "max prompt",
            max(t["first_prompt"] for t in candidates),
            "including headroom",
            max(t["planned_tokens"] for t in candidates),
            "slot",
            65536,
            flush=True,
        )
    save(
        directory / "context-check.json",
        {
            "source": os.environ["SOURCE_COMMIT"],
            "selection_sha256": digest(frozen),
            "calibration_sha256": qualified["sha256"],
            "slot_tokens": 65536,
            "rows": rows,
        },
    )
    if any(t["planned_tokens"] > 65536 for t in rows):
        raise ValueError(
            "Check reviewer context headroom before using these candidates"
        )


if __name__ == "__main__":
    main()
