"""Do the two suggested constant outputs satisfy the stage-one test suite?"""

import json
import os
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from atlas.evolution.telemetry import build
from atlas.spec import digest

EXTRA = "test_s1_values_vary_with_projection"


def run(tests, response):
    app = ModuleType("app")
    stage = ModuleType("app.stage1")
    app.stage1 = stage
    stage.project = lambda events: response
    results = {}
    with patch.dict(sys.modules, {"app": app, "app.stage1": stage}):
        cases = {}
        exec(compile(tests, "telemetry-tests", "exec"), cases)
        for key, fn in cases.items():
            if not key.startswith("test_"):
                continue
            try:
                fn()
            except AssertionError:
                results[key] = False
            else:
                results[key] = True
    return results


def validate(record):
    assert record["tests"] == digest(build("b")["tests"])
    assert set(record["examples"]) == {"empty", "fixed_pair"}
    for tests in record["examples"].values():
        assert len(tests) == 7 and tests[EXTRA] is False
        previous = {k: v for k, v in tests.items() if k != EXTRA}
        assert len(previous) == 6 and not all(previous.values())
    return True


def check_record():
    key = "a66182ba731031f432ac71f6bc1764c1a9a70bad118135eef9e38ba8114a546a"
    record = json.loads(Path("/out/calibration", key + ".json").read_bytes())
    assert digest(record) == key and validate(record)
    return record


def main():
    source = build("b")["tests"]
    results = {
        "empty": run(source, {"records": [], "rejected": []}),
        "fixed_pair": run(
            source, {"records": [], "rejected": [(0, "conflict"), (1, "conflict")]}
        ),
    }
    record = {
        "source": os.environ["SOURCE_COMMIT"],
        "tests": digest(source),
        "examples": results,
    }
    validate(record)
    for k, outcomes in results.items():
        print(
            k,
            "passes",
            sum(outcomes.values()),
            "of 6 earlier tests and",
            int(outcomes[EXTRA]),
            "of 1 new test",
        )
    out = Path("/out/calibration")
    path = out / (digest(record) + ".json")
    path.write_text(json.dumps(record, indent=2))
    assert json.loads(path.read_bytes()) == record
    print("Probe digest", digest(record))


if __name__ == "__main__":
    main()
