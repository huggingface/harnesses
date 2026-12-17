"""Small, aggregate-only board figure. No tasks, URLs, paths or model output."""

from html import escape

from atlas.evolution.presentation import CELL_NAMES
from atlas.exports import csv_file


def aggregate(data):
    n = data["audit"]["rounds"]
    if n == 0:
        return None
    ranked = data["baseline"]["ranked"][:3]
    assert sum(x["trials"] for x in ranked) == 120
    assert 1 <= n <= 6 and sum(x["passed"] for x in ranked) == 99
    scores = {(x["round"], x["cell"]): x for x in data["scores"]}
    assert len(scores) == len(data["scores"])
    trials = [t for t in data["trials"] if t["round"] <= n]
    assert len({t["id"] for t in trials}) == len(trials) == n * 36
    rows = []
    for cell in [*CELL_NAMES, "all"]:
        summary = {"configuration": CELL_NAMES.get(cell, "All six")}
        summary["selected_baseline_passed"] = sum(
            x["passed"] if cell == "all" else x["cell_passes"][cell] for x in ranked
        )
        summary["selected_baseline_trials"] = 120 if cell == "all" else 20
        for i in range(1, n + 1):
            item = scores[i, cell]
            k = 36 if cell == "all" else 6
            assert (
                item["trials"] == k
                and type(item["passed"]) is int
                and 0 <= item["passed"] <= k
            )
            observed = [
                t
                for t in trials
                if t["round"] == i and (cell == "all" or t["cell"] == cell)
            ]
            assert (
                len(observed) == k
                and sum(t["reward"] for t in observed) == item["passed"]
            )
            summary[f"round_{i}_passed"] = item["passed"]
            summary[f"round_{i}_trials"] = k
            summary[f"round_{i}_misses_without_writes"] = sum(
                not t["reward"] and not t["source_writes"] for t in observed
            )
        rows.append(summary)
    for k in list(rows[-1])[1:]:
        assert sum(r[k] for r in rows[:-1]) == rows[-1][k]
    misses = [t for t in trials if t["reward"] == 0]
    assert len(trials) == 36 * n and len(trials) - len(misses) == sum(
        rows[-1][f"round_{i}_passed"] for i in range(1, n + 1)
    )
    return {
        "n": n,
        "rows": rows,
        "misses": len(misses),
        "new_only": sum(x["first_miss_class"] == "newest_only" for x in misses),
        "original": sum(x["first_miss_class"] == "original" for x in misses),
        "paths": sum(t["missing_paths"] > 0 for t in misses),
        "recovered": sum(t["missing_paths"] > 0 and t["reward"] == 1 for t in trials),
    }


def render_figure(data):
    info = aggregate(data)
    if not info:
        return None
    n = info["n"]
    rows = info["rows"]
    columns = ["selected_baseline"] + [f"round_{i}" for i in range(1, n + 1)]
    labels = ["Start"] + [f"R{i}" for i in range(1, n + 1)]
    matrix = []
    for r in rows:
        cells = []
        for i, k in enumerate(columns):
            a, b = r[k + "_passed"], r[k + "_trials"]
            value = a / b
            if i == 0:
                color = "#e8ecec"
            else:
                color = [
                    "#f7ddcb",
                    "#f9ead8",
                    "#eef3e7",
                    "#d7efdf",
                    "#aedfc9",
                    "#76c9aa",
                    "#176c5e",
                ][round(value * 6)]
            ink = "#fff" if color == "#176c5e" else "#163931"
            cells.append(
                f'<td><div style="background:{color};color:{ink}">{a}/{b}</div></td>'
            )
        matrix.append(
            "<tr><th>" + escape(r["configuration"]) + "</th>" + "".join(cells) + "</tr>"
        )
    bars = []
    for i, k in enumerate(columns):
        a, b = rows[-1][k + "_passed"], rows[-1][k + "_trials"]
        bars.append(
            f'<div class="bar"><span>{labels[i]}</span><div class="track"><div style="width:{100 * a / b}%"></div></div><b>{a / b:.1%}</b></div>'
        )
    total = 36 * n
    m = info["misses"]
    text = f"{info['original']} of {m} misses failed an original test. {info['new_only']} missed only the newest stage."
    if m == 0:
        text = "Every configuration passed each graded task."
    sub = "Round 1" if n == 1 else f"Rounds 1 to {n}"
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<style>
*{box-sizing:border-box}body{margin:0;color:#153832;background:white;font:18px/1.4 Arial,sans-serif;font-variant-numeric:tabular-nums}
main{width:1280px;padding:46px 52px 38px}h1,h2,p{margin:0}
header{display:flex;justify-content:space-between;align-items:end;gap:26px}
.eyebrow{font-weight:bold;font-size:15px;letter-spacing:2px;color:#0b705d;text-transform:uppercase}
h1{font-size:41px;letter-spacing:-1.6px;line-height:1.16;margin-top:8px}h2{font-size:21px;letter-spacing:-.4px;margin-bottom:14px}
.number{font-size:36px;font-weight:bold;letter-spacing:-1px;text-align:right}.detail{color:#536b66;font-size:16px}
.intro{margin:16px 0 25px;color:#405b54;max-width:1070px;font-size:19px}
section{display:grid;grid-template-columns:310px 1fr;gap:40px;padding:24px 0;border-top:1px solid #c9d9d4;border-bottom:1px solid #c9d9d4}
table{width:100%;border-spacing:4px 5px;text-align:center;font-size:17px}
tbody th{text-align:left;font-weight:500;white-space:nowrap;width:248px;padding-right:10px}
td{padding:0}td div{padding:9px 5px;border-radius:6px;min-width:55px}
thead th{font-weight:600;color:#526b65;font-size:15px}
tr:last-child td div{font-weight:bold}tr:last-child th{font-weight:bold}
.bar{display:grid;grid-template-columns:48px auto 68px;gap:8px;align-items:center;margin-bottom:18px;font-size:17px}
.bar b{text-align:right}.track{height:20px;background:#edf3f0;border-radius:4px;overflow:hidden}.track div{height:100%;background:#197965;border-radius:4px}
.bar:first-child .track div{background:#849c95}.bars{margin-top:57px}
footer{padding-top:19px}.finding{font-weight:bold;font-size:20px;margin-bottom:10px}
</style><main><header><div><div class="eyebrow">Atlas &nbsp; / &nbsp; Tasksmith</div>
<h1>Repair scores by round</h1></div>"""
    page += f'<div><div class="number">{total - m}/{total}</div><div class="detail">{sub} · trials passed</div></div></header>'
    page += '<p class="intro">Each round adds a stage to queue retention, catalog snapshots and telemetry redaction. Six configurations attempt two variants per family. The sibling with fewer passes advances. Ties go to the lower fraction of checks passed, then the first task ID in alphabetical order.</p>'
    page += (
        '<section><div><h2>Overall pass rate</h2><div class="bars">'
        + "".join(bars)
        + "</div></div>"
    )
    page += (
        "<div><h2>Trials passed by harness and model</h2><table><thead><tr><th></th>"
        + "".join("<th>" + label + "</th>" for label in labels)
        + "</tr></thead><tbody>"
        + "".join(matrix)
        + "</tbody></table></div></section>"
    )
    page += (
        '<footer><p class="finding">'
        + text
        + '</p><p class="detail">Start includes repeated copies of the three selected starting states. Each round uses six distinct tasks and one graded trial per task and configuration. Tasks inherit earlier requirements, and selection depends on earlier scores.</p></footer></main></html>'
    )
    assert all(
        x not in page
        for x in (
            "href=",
            "src=",
            "http:",
            "https:",
            "/Users/",
            "/tmp/",
            "<script",
            "hf_",
        )
    )
    return page.encode(), csv_file(list(rows[0]), rows)
