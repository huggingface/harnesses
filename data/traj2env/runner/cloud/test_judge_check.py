"""A change in either the model pin or the challenge evidence invalidates the check."""

import pytest

from atlas.evolution.judge_model import PROTOCOL, REVIEWER, WEIGHTS_REV, WEIGHTS_SHA
from cloud.judge_check import verify


def record():
    results = []
    for name, why in [
        ("repair-71", "91 contradicts the expected sum 7"),
        ("repair-28", ""),
        ("repair-16", "TypeError contradicts the required ValueError"),
        ("repair-94", ""),
    ]:
        results.append(
            {
                "id": name,
                "record": {
                    "protocol": PROTOCOL,
                    "reviewer": REVIEWER,
                    "weight_revision": WEIGHTS_REV,
                    "weight_sha256": WEIGHTS_SHA,
                },
                "observed": {
                    "passed": not why,
                    "verdict": "FAIL" if why else "PASS",
                    "fn_issues": [why] if why else [],
                    "fp_issues": [],
                    "brittle_assertions": [],
                    "summary": "",
                },
            }
        )
    return {"fixtures": results}


def test_paired_examples():
    data = record()
    assert sorted(verify(data).values()) == ["FAIL", "FAIL", "PASS", "PASS"]


@pytest.mark.parametrize(
    "defect", ["hash", "verdict", "incorrect_reason", "duplicates", "pass_with_issue"]
)
def test_incomplete_checks(defect):
    data = record()
    cases = data["fixtures"]
    if defect == "hash":
        cases[1]["record"]["weight_sha256"] = "0" * 64
    elif defect == "verdict":
        cases[0]["observed"]["verdict"] = "PASS"
    elif defect == "incorrect_reason":
        cases[2]["observed"]["fn_issues"] = ["The starter raises NotImplementedError"]
    elif defect == "duplicates":
        cases.append(cases[3])
    else:
        cases[1]["observed"]["fp_issues"] = ["unresolved"]
    with pytest.raises(AssertionError):
        verify(data)
