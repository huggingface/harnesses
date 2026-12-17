"""Combine complete Harbor verdicts and provider receipts. No new inference."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from benchmark.generate import DRAWS, ENDPOINT, cohort, digest, prompt, request_body, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("output", type=Path)
    args, models, settings = cohort(parser)
    task_hash = json.loads(Path("validation.json").read_text())["harbor_task_checksum"]
    report = dict(
        task_checksum=task_hash,
        endpoint=ENDPOINT,
        settings=settings,
        prompt_sha256=digest(json.dumps(prompt(), sort_keys=True).encode()),
        draws_per_model=DRAWS,
        models=[],
    )
    requests = set()
    for model in models:
        key = model["key"]
        request = request_body(model, settings)
        route = request["model"]
        fingerprint = digest(json.dumps(request, sort_keys=True).encode())
        rows = []
        for i in range(1, DRAWS + 1):
            slot = f"{key}-{i}"
            row = json.loads((args.jobs / "scores" / f"{slot}.json").read_text())
            if (
                row["slot"] != slot
                or row["draw"] != i
                or row["route"] != route
                or row["request_sha256"] != fingerprint
                or row["task_checksum"] != task_hash
                or row["provider"].lower() != model["provider"]
                or not row["completion_id"]
                or row["completion_id"] in requests
            ):
                raise ValueError(f"Unmatched or duplicate request for {slot}")
            requests.add(row["completion_id"])
            if row["finish"] == "length":
                row["outcome"] = "no_code_at_limit" if row["extraction"] == "empty" else "truncated"
            elif row["extraction"] == "empty":
                row["outcome"] = "no_code"
            elif row.get("missing_exports"):
                row["outcome"] = "missing_api"
            elif row["passed"] is None:
                row["outcome"] = "invalid_python"
            else:
                row["outcome"] = "solved" if row["reward"] else "failed"
            rows.append(row)
        complete = [r for r in rows if r["outcome"] in ("solved", "failed")]
        failed = Counter(name for r in complete for name in r["failed_tests"])
        summary = dict(
            key=key,
            model=model["model"],
            provider=model["provider"],
            solved=sum(r["reward"] == 1 for r in rows),
            complete=len(complete),
            median_seconds=median(r["seconds"] for r in rows),
            median_output_tokens=median(r["output_tokens"] for r in rows),
            reported_cost_usd=round(sum(r["cost_usd"] for r in rows), 10),
            failed_tests_complete_only=dict(failed.most_common()),
            trials=rows,
        )
        report["models"].append(summary)
        print(
            key,
            summary["solved"],
            [r["passed"] if r in complete else r["outcome"] for r in rows],
            summary["median_seconds"],
            summary["reported_cost_usd"],
        )
    report["reported_cost_usd"] = round(sum(m["reported_cost_usd"] for m in report["models"]), 10)
    save(args.output, report)


if __name__ == "__main__":
    main()
