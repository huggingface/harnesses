"""Network-free UI checks on synthetic routes to the exact release bytes."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    directory = Path("/tmp/dashboard-check")
    data = json.loads(Path("/tmp/audited.json").read_text())
    length_report = json.loads((directory / "response-lengths.json").read_text())
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            executable_path="/usr/bin/chromium",
            args=["--disable-dev-shm-usage", "--disable-background-networking"],
        )
        for width, height in ((1440, 1000), (390, 844)):
            tab = browser.new_page(
                viewport={"width": width, "height": height}, offline=True
            )
            errors = []
            tab.on(
                "pageerror",
                lambda e, errors=errors: errors.append(
                    type(e).__name__ + ":" + str(e)[:165]
                ),
            )
            tab.set_default_timeout(4000)
            tab.goto((directory / "index.html").as_uri())
            assert tab.locator("#phase").is_visible()
            assert tab.locator("#open-evolution").is_visible()
            tab.locator("#open-evolution").click()
            assert tab.locator("#evo").is_visible()
            assert not tab.locator("#phase").is_visible()
            assert tab.locator("#evo .task").count() == len(data["variants"]), errors
            assert tab.locator("#evo #scores tbody tr").count() == 7
            assert tab.locator("#evo #plot .barcell").count() == 7

            lengths = json.loads(tab.locator("#evo-data").text_content())["lengths"]
            assert lengths == length_report["by_model"]
            assert tab.locator("#evo #lengths tbody tr").count() == len(lengths) == 3
            assert sum(g["trials"] for g in lengths.values()) == data["audit"]["trials"]
            for i, (model, group) in enumerate(lengths.items()):
                values = tab.locator("#evo #lengths tbody tr").nth(i).locator("td").all_text_contents()
                rows = [t for t in data["trials"] if t["model"] == model]
                assert values[-1] == f"{sum(t['reward'] for t in rows)}/{len(rows)}"
                for metric, cell in zip(["below_limit", "at_limit", "missing"], values[1:4], strict=True):
                    totals = group["by_final"][metric]
                    expected = f"{totals['passed']}/{totals['trials']}" if totals["trials"] else "·"
                    assert cell == expected

            def check_breakdown(rows):
                totals = [
                    sum(t["reward"] for t in rows),
                    sum(
                        t["verifier_status"] == "graded"
                        and t["first_failed_stage"] == 0
                        for t in rows
                    ),
                    sum(
                        t["verifier_status"] == "graded"
                        and 0 < (t["first_failed_stage"] or 0) < t["round"]
                        for t in rows
                    ),
                    sum(
                        t["verifier_status"] == "graded"
                        and t["first_failed_stage"] == t["round"]
                        for t in rows
                    ),
                    sum(t["verifier_status"] == "invalid_submission" for t in rows),
                    len(rows),
                ]
                cells = tab.locator("#evo #breakdown tfoot td").all_text_contents()
                assert list(map(int, cells)) == totals and sum(totals[:-1]) == len(rows)
                assert tab.locator("#evo #breakdown tbody tr").count() == len(
                    {t["round"] for t in rows}
                )
                assert "0 / 0" not in tab.locator("#evo #diagnostics").inner_text()
                misses = [t for t in rows if not t["reward"]]
                if misses:
                    counts = tab.locator("#evo #diagnostics b").all_text_contents()
                    assert len(counts) == 6
                    assert counts[:2] == [
                        f"{sum(t['source_writes'] == 0 for t in misses)} / {len(misses)}",
                        f"{sum(t['termination'] == 'finished_without_submit' for t in misses)} / {len(misses)}",
                    ]
                capped = length_report["overall"]["by_final"]["at_limit"]
                note = tab.locator("#evo #limit-note").inner_text()
                assert note.startswith(f"{capped['trials']} trials reached ")
                assert f"{capped['with_source_writes']} recorded a source write and {capped['passed']} passed." in note

            check_breakdown(data["trials"])
            assert (
                tab.locator("#evo #throughput tbody tr").count()
                >= data["audit"]["rounds"]
            )
            assert "undefined" not in tab.locator("#evo #speed-note").inner_text()
            assert tab.locator("#evo .selection").count() == 6 * data["audit"]["rounds"]
            tab.locator("#evo #config").select_option("pi-qwen")
            subset = [t for t in data["trials"] if t["cell"] == "pi-qwen"]
            check_breakdown(subset)
            assert tab.locator("#evo #scores .chosen").count() == 1
            tab.locator("#evo #family").select_option("queue")
            assert tab.locator("#evo .task").count() == sum(
                x["family"] == "queue" for x in data["variants"]
            )
            tab.locator("#evo #round").select_option("1")
            assert tab.locator("#evo .task").count() == 2
            check_breakdown(
                [t for t in subset if t["round"] == 1 and t["family"] == "queue"]
            )
            tab.locator("#evo .task").first.click()
            assert (
                "Selected A"
                in tab.locator("#evo details[open] .selection").inner_text()
            )
            assert (
                "Task ID settled"
                in tab.locator("#evo details[open] .selection").inner_text()
            )
            assert tab.locator("#evo details[open] tbody tr").count() == 6
            assert (
                tab.locator("#evo details[open] code")
                .inner_text()
                .startswith("cr.hf.co/")
            )
            assert tab.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth+1"
            )
            tab.locator("#evo #baseline").click()
            assert tab.locator("#phase").is_visible()
            assert not tab.locator("#evo").is_visible()
            tab.goto((directory / "index.html").as_uri() + "?p=evolution.html")
            assert tab.locator("#evo").is_visible()
            tab.goto((directory / "evolution.html").as_uri())
            assert tab.locator("#evo .task").count() == len(data["variants"])
            assert tab.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth+1"
            )
            tab.goto((directory / "offline.html").as_uri())
            check_breakdown(data["trials"])
            paths = set(json.loads((directory / "paths.json").read_text()))
            links = set(
                tab.locator("#evo a").evaluate_all(
                    'items => items.map(item => item.getAttribute("href"))'
                )
            )
            assert {
                "atlas.html",
                "atlas/evolution/results.md",
                "atlas/evolution/diagnostics.csv",
            } <= links
            assert links <= paths, sorted(links - paths)[:4]
            assert len([p for p in links if "/traces/" in p]) == len(data["trials"])
            assert not errors, errors
            print(
                "Dashboard checked", width, height, len(links), "verified offline links"
            )
            tab.close()
        if (directory / "summary.html").is_file():
            tab = browser.new_page(
                viewport={"width": 1280, "height": 920}, offline=True
            )
            tab.goto((directory / "summary.html").as_uri())
            assert tab.locator("tbody tr").count() == 7
            assert tab.locator(".bar").count() == data["audit"]["rounds"] + 1
            assert tab.evaluate("document.documentElement.scrollWidth <= 1280")
            tab.locator("main").screenshot(path=str(directory / "summary.png"))
            tab.close()
        browser.close()


if __name__ == "__main__":
    main()
