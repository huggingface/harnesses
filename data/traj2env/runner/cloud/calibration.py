"""Two synthetic repair tasks with identical stubs and one different assertion."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tasksmith.gate import run_blind_parity_judge

from atlas.evolution.author import AUTHOR, REVIEWER
from atlas.evolution.review import Review
from atlas.spec import digest


class Log:
    def __init__(self):
        self.items = []

    def log(self, name, data):
        assert name == "blind_parity_judge"
        self.items.append(data)


def example(root, name, value):
    directory = root / name
    (directory / "environment/app").mkdir(parents=True)
    (directory / "tests").mkdir()
    (directory / "instruction.md").write_text(
        "Repair app.totals.net(amounts). Return the signed sum of the integers in the input list. "
        "Return zero for an empty list. Leave the input list unchanged. Only the return value "
        "and preservation of the input are part of the interface.\n"
    )
    (directory / "environment/app/totals.py").write_text(
        "def net(amounts):\n    raise NotImplementedError\n"
    )
    (directory / "tests/test.sh").write_text(
        "python -m pytest /tests/test_outputs.py\n"
    )
    (directory / "tests/test_outputs.py").write_text(
        "from app.totals import net\n\ndef test_examples():\n"
        "    assert net([]) == 0\n    assert net([3,5]) == 8\n    assert net([-8]) == -8\n"
        "    for x in range(-10,11):\n        data = [x, x, 7]\n        assert net(data) == 2*x + 7\n"
        "        assert data == [x,x,7]\n"
        "\ndef test_mixed():\n"
        f"    assert net([5,-2,4]) == {value}\n"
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


def main():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        # Task IDs convey no expected result to the reviewer.
        different = example(root, "repair-71", 91)
        same = example(root, "repair-28", 7)
    record = {"source": os.environ["SOURCE_COMMIT"], "fixtures": [different, same]}
    out = Path("/out/calibration")
    out.mkdir(exist_ok=True)
    dest = out / (digest(record) + ".json")
    dest.write_text(json.dumps(record, indent=2))
    assert json.loads(dest.read_bytes()) == record
    report(record)


def report(record):
    different, same = record["fixtures"]
    assert different["id"] == "repair-71" and same["id"] == "repair-28"
    assert all(x["record"]["protocol"] == "test-contract-v2" for x in (different, same))
    good = same["observed"]
    bad = different["observed"]
    categories = ("fn_issues", "fp_issues", "brittle_assertions")
    assert (
        good["passed"]
        and good["verdict"] == "PASS"
        and not any(good[k] for k in categories)
    )
    assert not bad["passed"] and bad["verdict"] == "FAIL"
    hits = [
        k
        for k in categories
        if any(
            all(marker in issue for marker in ("test_mixed", "91", "7"))
            for issue in bad[k]
        )
    ]
    assert hits, (
        "The review must identify the specific contradictory test and both outcomes"
    )
    print("Matching assertion accepted. Specific contradictory assertion rejected.")
    print(
        "Error category",
        "PASS" if hits == ["fn_issues"] else "FAIL",
        hits,
        "expected fn_issues",
    )
    return {
        "detected": True,
        "observed_categories": hits,
        "correct_category": hits == ["fn_issues"],
    }


def check_record():
    expected = "7d942792b9fd144cff15d730a4a4bb1b9c1ab085cded753cc60081fe0cdebe25"
    record = json.loads((Path("/out/calibration") / (expected + ".json")).read_bytes())
    assert digest(record) == expected
    return record, report(record)


if __name__ == "__main__":
    main()
