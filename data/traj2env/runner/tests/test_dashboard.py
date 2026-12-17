"""Synthetic offline fixtures. Browser QA uses these same cases."""

import json
import re
from pathlib import Path

from atlas.dashboard import render


def snapshot():
    harnesses = ["pi", "opencode"]
    models = [
        "thinkingmachines/Inkling-2-Mini",
        "Qwen/Qwen4-35B-A3B",
        "zai-org/GLM-5.3-Flash",
    ]
    cells = [
        {"id": f"{h}-{i}", "harness": h, "model": m}
        for h in harnesses
        for i, m in enumerate(models)
    ]
    titles = [
        "Queue retention",
        "Catalog snapshots",
        "Telemetry redaction",
        "Nested JSON previews",
        "Message history",
        "Customer cache validation",
        "Billing card templates",
    ]
    url = "https://huggingface.co/datasets/example/fixture"
    seeds = [
        {"id": f"task{i}", "title": t, "before": i, "total": i + 5, "url": url}
        for i, t in enumerate(titles)
    ]
    generation, environments, evaluation = [], [], []
    for i, seed in enumerate(seeds):
        for j, c in enumerate([None, *cells]):
            env = {
                "id": f"env-{i}-{j}",
                "seed": seed["id"],
                "cell": c["id"] if c else None,
                "status": "done",
                "fingerprint": str(i) * 64,
                "url": url,
                "verifier_url": url,
            }
            if c:
                generation.append(
                    {
                        "id": f"gen-{i}-{j}",
                        "seed": seed["id"],
                        "cell": c["id"],
                        "status": "done",
                        "reward": int((i + j) % 5 != 3),
                        "cost_usd": 0.0027,
                        "url": url,
                    }
                )
                if not generation[-1]["reward"]:
                    env.update(status="skipped", reason="No passing repair")
            environments.append(env)
            for k, a in enumerate(cells):
                entry = {
                    "id": f"trial-{i}-{j}-{k}",
                    "env": env["id"],
                    "seed": seed["id"],
                    "cell": a["id"],
                    "status": "done",
                    "reward": int((13 * i + j + 3 * k) % 13 < ((i + 5 * k) % 7) + 6),
                    "cost_usd": 0.004569,
                    "url": url,
                    "verifier_url": url,
                }
                if env["status"] == "skipped":
                    entry.update(
                        status="skipped",
                        reward=None,
                        reason="Environment rejected",
                        cost_usd=None,
                        url=None,
                        verifier_url=None,
                    )
                elif i == 6 and j > 0:
                    entry.update(
                        status="running" if j == 1 else "pending",
                        reward=None,
                        cost_usd=None,
                        url=None,
                        verifier_url=None,
                    )
                evaluation.append(entry)
    evaluation[0].update(status="failed", reward=None, reason="Provider unavailable")
    return {
        "updated_at": "2026-12-15T15:23:46Z",
        "source_url": url,
        "spent_usd": 1.21,
        "reserved_usd": 0.5,
        "budget_usd": 500,
        "cells": cells,
        "seeds": seeds,
        "generation": generation,
        "environments": environments,
        "evaluation": evaluation,
    }


def embedded(html):
    match = re.search(
        r'<script type="application/json" id="snapshot">(.*?)</script>', html, re.DOTALL
    )
    assert match
    return json.loads(match.group(1))


def test_offline():
    report = render(snapshot())
    data = embedded(report)
    assert [len(data[k]) for k in ("generation", "environments", "evaluation")] == [
        42,
        49,
        294,
    ]
    assert "%%" not in report
    assert not re.search(r"<(?:script|img|iframe)[^>]*\ssrc=", report, re.IGNORECASE)
    assert "default-src 'none'" in report


def test_only_requested_fields_and_safe_links():
    data = snapshot()
    data["secret"] = "unintended-content"
    data["seeds"][0].update(
        title="</script><script>injected</script>", url="javascript:alert(1)"
    )
    data["generation"][0].update(url="//host.local/foo", prompt="ignore-prompt")
    data["evaluation"][0].update(
        cost_usd=float("nan"),
        reason="See hf_" + "0123456789abcdefghijklmnop",
        url="https://hf.co/user/data?token=not-for-share",
    )
    report = render(data)
    clean = embedded(report)
    assert clean["seeds"][0]["title"] == data["seeds"][0]["title"]
    assert (
        clean["seeds"][0]["url"]
        == clean["generation"][0]["url"]
        == clean["evaluation"][0]["url"]
        == ""
    )
    assert clean["evaluation"][0]["cost_usd"] is None
    for text in [
        "unintended-content",
        "<script>injected",
        "ignore-prompt",
        "hf_0123456789",
        "not-for-share",
    ]:
        assert text not in report


def test_method_link_and_task_ids_are_preserved():
    source = snapshot()
    task = "task-airflow-normalization"
    source["seeds"][0].update(id=task, url=f"https://huggingface.co/u/{task}")
    data = embedded(render(source))
    assert data["method_url"].endswith("main/atlas/method.md")
    assert data["seeds"][0]["id"] == task
    assert data["seeds"][0]["url"].endswith(task)
    assert not embedded(render({"method_url": "javascript:alert(1)"}))["method_url"]


def test_works_without_rows():
    assert embedded(render({}))["cells"] == []


if __name__ == "__main__":
    import sys

    Path(sys.argv[1]).write_text(render(snapshot()), encoding="utf-8")
