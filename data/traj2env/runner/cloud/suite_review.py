"""Check both sides of the distinction between individual tests and a whole suite."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tasksmith.gate import run_blind_parity_judge

from atlas.evolution.author import AUTHOR
from atlas.evolution.judge_model import REVIEWER, WEIGHTS_REV, WEIGHTS_SHA
from atlas.evolution.plan import BASE
from atlas.evolution.review import FINAL_PROTOCOL, Review
from atlas.spec import digest, read, save
from cloud.calibration import Log, example
from cloud.judge_check import validate_token, verify


def parity(root, name, include_odd):
    directory = root / name
    (directory / "environment/app").mkdir(parents=True)
    (directory / "environment/checks").mkdir()
    (directory / "tests").mkdir()
    (directory / "instruction.md").write_text(
        "Implement app.labels.classify(n). For any integer n, return the string 'even' when n "
        "is divisible by 2 and 'odd' otherwise. Only the return value is graded. "
        "Visible examples are in checks/test_public.py.\n"
    )
    (directory / "environment/app/labels.py").write_text(
        "def classify(n):\n    raise NotImplementedError\n"
    )
    (directory / "environment/checks/test_public.py").write_text(
        "from app.labels import classify\n\ndef test_examples():\n"
        "    assert classify(3) == 'odd'\n    assert classify(8) == 'even'\n"
    )
    (directory / "tests/test.sh").write_text(
        "python -m pytest /tests/test_outputs.py\n"
    )
    core = (
        "from app.labels import classify\n\n"
        "def test_zero():\n    assert classify(0) == 'even'\n\n"
        "def test_multiples():\n"
        "    for n in range(-500, 501):\n        assert classify(2*n) == 'even'\n"
    )
    if include_odd:
        core += (
            "\ndef test_between():\n"
            "    for n in range(-500, 501):\n        assert classify(2*n+1) == 'odd'\n"
        )
    (directory / "tests/test_outputs.py").write_text(core)
    logger = Log()
    result = run_blind_parity_judge(
        directory,
        llm_client=Review(directory),
        author_model=AUTHOR,
        reviewer_model=REVIEWER,
        fallback_reviewer_model=None,
        trajectory=logger,
    )
    print("Calibration", name, result.verdict, result.summary[:320])
    assert len(logger.items) == 1
    return {"id": name, "observed": result.model_dump(), "record": logger.items[0]}


def confirm(document):
    rows = document["fixtures"]
    assert len(rows) == len({r["id"] for r in rows}) == 6
    for row in rows:
        rec = row["record"]
        assert rec["protocol"] == FINAL_PROTOCOL and rec["reviewer"] == REVIEWER
        assert (
            rec["weight_sha256"] == WEIGHTS_SHA
            and rec["weight_revision"] == WEIGHTS_REV
        )
        assert rec["draft_sha256"] == row["preliminary"]["request_sha256"]
        assert row["preliminary"]["reviewer"] == REVIEWER
        assert row["preliminary"]["weight_sha256"] == WEIGHTS_SHA
    checked = verify(
        {"fixtures": [r for r in rows if r["id"] not in ("repair-42", "repair-81")]},
        FINAL_PROTOCOL,
    )
    outcomes = {r["id"]: r["observed"] for r in rows}
    bad, good = outcomes["repair-81"], outcomes["repair-42"]
    assert not bad["passed"] and bad["verdict"] == "FAIL" and bad["fp_issues"]
    assert any(
        "even" in issue.lower() and "odd" in issue.lower()
        for issue in [*bad["fp_issues"], bad["summary"]]
    )
    assert good["passed"] and good["verdict"] == "PASS"
    assert not any(good[k] for k in ("fn_issues", "fp_issues", "brittle_assertions"))
    return {**checked, "repair-42": good["verdict"], "repair-81": bad["verdict"]}


def check_record():
    key = "6f683092c6179faeda3f1e83eab07aa9df6ac1fef1d3dde48422fdee4251d489"
    data = read(Path("/out/calibration", key + ".json"))
    assert digest(data) == key
    return data, confirm(data)


def main():
    # The first four requests have already been served. The reviewer reuses a
    # cached response only on the exact same request hash and pinned weights.
    original = read(
        Path(
            "/out/calibration/c257db520d55db0ec6e965a959baf5c5c930d30bfed323f93675d79ac30b8cb5.json"
        )
    )
    assert (
        digest(original)
        == "c257db520d55db0ec6e965a959baf5c5c930d30bfed323f93675d79ac30b8cb5"
    )
    verify(original)
    for row in original["fixtures"]:
        rec = row["record"]
        save(BASE / "reviews" / row["id"] / (rec["request_sha256"] + ".json"), rec)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        items = [
            parity(root, "repair-81", False),
            parity(root, "repair-42", True),
            example(root, "repair-71", 91),
            validate_token(root, "repair-94", "ValueError"),
            validate_token(root, "repair-16", "TypeError"),
            example(root, "repair-28", 7),
        ]
    for row in items:
        row["preliminary"] = read(
            BASE / "reviews" / row["id"] / (row["record"]["draft_sha256"] + ".json")
        )
    data = {"source": os.environ["SOURCE_COMMIT"], "fixtures": items}
    path = Path("/out/calibration", digest(data) + ".json")
    path.write_text(json.dumps(data, indent=2))
    assert read(path) == data
    print("Calibration record", digest(data), flush=True)
    print("Verified", confirm(data), flush=True)


if __name__ == "__main__":
    main()
