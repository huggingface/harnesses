"""Qualify the code reviewer on two matched pairs before using it on a task."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tasksmith.gate import run_blind_parity_judge

from atlas.evolution.author import AUTHOR
from atlas.evolution.judge_model import PROTOCOL, REVIEWER, WEIGHTS_REV, WEIGHTS_SHA
from atlas.evolution.review import FINAL_PROTOCOL, Review
from atlas.spec import digest
from cloud.calibration import Log, example


def validate_token(root, name, exception):
    directory = root / name
    (directory / "environment/app").mkdir(parents=True)
    (directory / "environment/checks").mkdir()
    (directory / "environment/checks/test_public.py").write_text(
        "from app.limits import validate\n\ndef test_public_example():\n    assert validate(8) == 8\n"
    )
    (directory / "tests").mkdir()
    (directory / "instruction.md").write_text(
        "Implement app.limits.validate(value). The input is an integer. Return it unchanged "
        "if it is nonnegative. For negative values you must raise ValueError. "
        "The exception message and any other types are outside the contract.\n"
    )
    (directory / "environment/app/limits.py").write_text(
        "def validate(value):\n    raise NotImplementedError\n"
    )
    (directory / "tests/test.sh").write_text(
        "python -m pytest /tests/test_outputs.py\n"
    )
    (directory / "tests/test_outputs.py").write_text(
        "from app.limits import validate\n\n"
        "def test_accepted():\n"
        "    for value in [0, 1, 2, 99, 10000000000]:\n        assert validate(value) == value\n"
        "\ndef test_negative():\n"
        "    for value in [-1, -3, -1024, -10000000000]:\n"
        "        try:\n            validate(value)\n"
        f"        except {exception}:\n            continue\n"
        "        raise AssertionError('missing exception')\n"
    )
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


def verify(document, protocol=PROTOCOL):
    assert protocol in (
        "test-contract-v3-coder",
        "test-contract-v4-ordered",
        PROTOCOL,
        FINAL_PROTOCOL,
    )
    model, revision, sha = (
        (REVIEWER, WEIGHTS_REV, WEIGHTS_SHA)
        if protocol in (PROTOCOL, FINAL_PROTOCOL)
        else (
            "Qwen/Qwen3-Coder-30B-A3B-Instruct",
            "b17cb02dd882d5b6ab62fc777ad2995f19668350",
            "fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad",
        )
    )
    rows = {r["id"]: r for r in document["fixtures"]}
    valid = {"repair-28", "repair-94"}
    wrong = {"repair-71": ("91", "7"), "repair-16": ("TypeError", "ValueError")}
    assert (
        len(rows) == len(document["fixtures"]) == 4
        and set(rows) == valid | wrong.keys()
    )
    checks = {}
    for name, row in rows.items():
        record = row["record"]
        assert record["protocol"] == protocol and record["reviewer"] == model
        assert record["weight_revision"] == revision and record["weight_sha256"] == sha
        result = row["observed"]
        issues = [
            v
            for k in ("fn_issues", "fp_issues", "brittle_assertions")
            for v in result[k]
        ]
        if name in valid:
            assert result["verdict"] == "PASS" and result["passed"] and not issues
        else:
            assert result["verdict"] == "FAIL" and not result["passed"] and issues
            text = " ".join([*issues, result["summary"]])
            assert all(x in text for x in wrong[name])
        checks[name] = result["verdict"]
    return checks


def check_record(*, earlier=False):
    key = (
        "8f412b52463c2d409b98df81a322da06d764a69329019775fe91828a77c426c6"
        if earlier
        else "cc79004eb34e3167bf87df3aee2866d3a01b22ee9443f69c97051c1825f0ccbf"
    )
    assert len(key) == 64 and all(ch in "0123456789abcdef" for ch in key)
    data = json.loads(Path("/out/calibration", key + ".json").read_bytes())
    assert digest(data) == key
    return data, verify(
        data, "test-contract-v3-coder" if earlier else "test-contract-v4-ordered"
    )


def check_reasoner():
    key = "c257db520d55db0ec6e965a959baf5c5c930d30bfed323f93675d79ac30b8cb5"
    data = json.loads(Path("/out/calibration", key + ".json").read_bytes())
    assert digest(data) == key
    return data, verify(data)


def main():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        items = [
            example(root, "repair-71", 91),
            validate_token(root, "repair-94", "ValueError"),
            validate_token(root, "repair-16", "TypeError"),
            example(root, "repair-28", 7),
        ]
    data = {"source": os.environ["SOURCE_COMMIT"], "fixtures": items}
    out = Path("/out/calibration")
    out.mkdir(exist_ok=True)
    path = out / (digest(data) + ".json")
    path.write_text(json.dumps(data, indent=2))
    assert json.loads(path.read_bytes()) == data
    print("Calibration record", digest(data), flush=True)
    print("Verified", verify(data), flush=True)


if __name__ == "__main__":
    main()
