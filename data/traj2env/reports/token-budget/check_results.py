"""Recompute the primary comparisons from the CSVs with the Python standard library."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    if (HERE / "SHA256SUMS").exists():
        for line in (HERE / "SHA256SUMS").read_text().splitlines():
            expected, file = line.split("  ", 1)
            assert Path(file).name == file
            assert hashlib.sha256((HERE / file).read_bytes()).hexdigest() == expected, (
                file
            )
    verified = rows("trials.csv")
    pairs = rows("pairs.csv")
    summary = json.loads((HERE / "summary.json").read_text())
    tasks = rows("by-task.csv")
    assert len(verified) == 540 and len(pairs) == 270 and len(tasks) == 9
    scores = {}
    support = set()
    unique = set()
    for r in verified:
        assert r["id"] not in unique
        unique.add(r["id"])
        c = int(r["max_tokens"])
        assert c in (32768, 65536) and int(r["max_actual"]) <= c
        assert r["id"] == r["env"] + "--by--" + r["base_cell"] + (
            "-b32" if c == 32768 else "-b64"
        )
        k = (r["parent"], r["model"], r["harness"])
        support.add(k)
        key = (*k, r["arm"], c)
        assert key not in scores
        score = float(r["reward"])
        assert score in (0, 1)
        scores[key] = int(score)
    assert len(support) == 54
    assert {r["low_id"] for r in pairs} | {r["high_id"] for r in pairs} == unique
    by_id = {r["id"]: r for r in verified}
    for r in pairs:
        assert r["low_id"][:-4] == r["high_id"][:-4]
        assert int(r["low"]) == int(float(by_id[r["low_id"]]["reward"]))
        assert int(r["high"]) == int(float(by_id[r["high_id"]]["reward"]))
        assert int(r["change_in_gap"]) == int(r["high"]) - int(r["original_64"]) - int(
            r["low"]
        ) + int(r["original_32"])
    print(
        "Version".ljust(16), "32K       64K        Gap 32K     Gap 64K     Gap change"
    )
    for a in ("original", "steps", "strict", "web", "combined"):
        expected = summary["primary"][a]
        counts = []
        gaps = []
        for cap, k in [(32768, "low"), (65536, "high")]:
            control = [scores[(*s, "original", cap)] for s in sorted(support)]
            target = [scores[(*s, a, cap)] for s in sorted(support)]
            change = Counter(v - u for u, v in zip(control, target))
            counts.append(sum(target))
            gaps.append((sum(target) - sum(control)) * 100 / 54)
            assert change[1] == expected[k]["vs_original"]["gains"]
            assert change[-1] == expected[k]["vs_original"]["losses"]
            assert sum(target) == expected[k]["diagnostics"]["passed"]
            for row in tasks:
                task_outcomes = [
                    scores[(*s, a, cap)] for s in support if s[0] == row["parent"]
                ]
                assert len(task_outcomes) == 6 and sum(task_outcomes) == int(
                    row[a + ("_32" if cap == 32768 else "_64")]
                )
        contrast = gaps[1] - gaps[0]
        assert abs(contrast - expected["interaction_pp"]) < 1e-6
        assert (
            abs(
                contrast
                - sum(int(r["change_in_gap"]) for r in pairs if r["arm"] == a)
                * 100
                / 54
            )
            < 1e-6
        )
        print(
            f"{a:16s} {counts[0]:2d}/54     {counts[1]:2d}/54      {gaps[0]:+5.1f} pp    {gaps[1]:+5.1f} pp    {contrast:+5.1f} pp"
        )
    checks = rows("supplement.csv")
    assert {r["id"] for r in checks} == {
        r["id"] for r in verified if r["arm"] != "original" and float(r["reward"]) == 1
    }
    assert len({r["id"] for r in checks}) == len(checks)
    print(
        "Confirmed all 540 grades, 270 cap pairs and",
        len(checks),
        "additional test sets in the exported tables.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    main()
