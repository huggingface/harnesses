"""Board-safe throughput figure and CSV from the frozen performance report."""

import math
import subprocess

from atlas.exports import csv_file
from cloud.performance import _combine, _median, _rates, _time


_MODES = {
    "early": "Initial",
    "cpu": "CPU reviewer",
    "parallel": "Parallel",
    "mixed": "Mixed",
    "unattributed": "Unattributed",
}


def _metric(value):
    # No free text, job IDs, timestamps or request data cross into the artifacts.
    if value is not None:
        assert type(value) in (int, float) and math.isfinite(value) and value >= 0
    return value


def _aggregate(info):
    rounds = [r for r in info["rounds"] if r["complete"]]
    if len(rounds) < 3:
        return None
    assert len(rounds) <= 6
    base = rounds[1]["wall_s"] if rounds[1]["mode"] == "cpu" else None
    rows = []
    for n, r in enumerate(rounds, 1):
        assert r["round"] == n and r["mode"] in _MODES
        assert r["graded"] == 36 and r["admitted"] == 6
        # A missing boundary must stay missing. Do not start the clock at the
        # first solver call or the first GPU job, even in a mixed round.
        seconds = None
        if r["start_utc"] is not None:
            assert n > 1 and r["start_utc"] == rounds[n - 2]["end_utc"]
            seconds = (_time(r["end_utc"]) - _time(r["start_utc"])).total_seconds()
            assert seconds > 0
        rates = _rates(36, 6, seconds)
        assert all(r[k] == v for k, v in rates.items())
        row = dict(
            scope="round",
            round=n,
            mode=r["mode"],
            **rates,
            speedup_vs_r2=round(base / seconds, 3) if base and seconds else None,
            median_evaluation_s=_metric(r["median_evaluation_s"]),
            peak_graded_sessions=_metric(r["peak_graded_sessions"]),
            peak_reviewers=_metric(r["peak_reviewers"]),
            provider_requests=_metric(r["provider"]["requests"]),
            http_429=_metric(r["provider"]["http_429"]),
            recorded_attempts=_metric(r["attempts"]["recorded"]),
            confirmed_infrastructure=_metric(r["attempts"]["confirmed_infrastructure"]),
        )
        rows.append(row)
    after = _combine(rows[2:], base)
    assert after == info["post_round_2"]

    benchmark = {}
    batches = info["calibration"]
    if batches:
        cpu = _metric(batches[0]["cpu_sum_s"])
        assert cpu and all(b["cpu_sum_s"] == cpu for b in batches)
        gpu = _median(_metric(b["gpu_wall_s"]) for b in batches)
        assert gpu and gpu > 0
        benchmark = dict(
            scope="reviewer_calibration",
            fixtures=6,
            gpu_batches=len(batches),
            cpu_call_sum_s=cpu,
            median_gpu_batch_s=gpu,
            calibration_speedup=round(cpu / gpu, 3),
        )
    return rows, after, benchmark


def _page(rows, after, benchmark):
    def fmt(x, digits=1, suffix=""):
        return "—" if x is None else f"{x:.{digits}f}{suffix}"

    title = fmt(after["speedup_vs_r2"], 2, "×")
    timed = ", ".join(f"R{i}" for i in after["rounds"])
    subtitle = (
        f"{timed} vs R2"
        if after["speedup_vs_r2"] is not None
        else "No verified comparison"
    )
    highest = max(r["grades_per_hour"] or 0 for r in rows)
    lines = []
    for r in rows:
        rate = r["grades_per_hour"]
        bar = ""
        if rate is not None:
            bar = f'<div class="track"><div style="width:{100 * rate / highest:.3f}%"></div></div>'
        minutes = r["wall_s"] / 60 if r["wall_s"] else None
        lines.append(f"""
<div class="row {r["mode"]}">
<b>R{r["round"]}</b><span>{_MODES[r["mode"]]}</span>
<div class="plot">{bar}<b>{fmt(rate)}</b></div>
<b>{fmt(r["speedup_vs_r2"], 2, "×")}</b><span>{fmt(minutes)}</span>
<span>{fmt(r["admissions_per_hour"])}</span>
<span>{fmt(r["peak_graded_sessions"], 0)}</span>
<span>{fmt(r["peak_reviewers"], 0)}</span></div>""")

    finding = ""
    if after["rounds"]:
        finding = (
            f"<p class='finding'>{after['graded']} grades in {after['wall_s'] / 60:.1f} minutes "
            f"across timed rounds after R2. That averages {after['grades_per_hour']:.1f} graded trials per hour.</p>"
        )
    calibration = ""
    if benchmark:
        batches = benchmark["gpu_batches"]
        sample = "one batch" if batches == 1 else f"median of {batches} batches"
        calibration = f"""
<aside><b>Reviewer calibration only &nbsp; {benchmark["calibration_speedup"]:.2f}×</b>
<p>For six two-pass cases, CPU call durations summed to {benchmark["cpu_call_sum_s"]:.1f} s.
The H200 ran the cases together in {benchmark["median_gpu_batch_s"]:.1f} s ({sample}).
This ratio combines hardware and parallelism.</p></aside>"""
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<style>
*{{box-sizing:border-box}}body{{margin:0;color:#153832;background:white;font:18px/1.4 Arial,sans-serif;font-variant-numeric:tabular-nums}}
main{{width:1280px;padding:46px 52px 38px}}h1,p{{margin:0}}
header{{display:flex;justify-content:space-between;align-items:end;gap:26px}}
.eyebrow{{font-weight:bold;font-size:15px;letter-spacing:2px;color:#0b705d;text-transform:uppercase}}
h1{{font-size:41px;letter-spacing:-1.6px;line-height:1.16;margin-top:8px}}
.number{{font-size:36px;font-weight:bold;letter-spacing:-1px;text-align:right}}.detail{{color:#536b66;font-size:16px}}
.intro{{margin:16px 0 25px;color:#405b54;max-width:1070px;font-size:19px}}
section{{border-block:1px solid #c9d9d4;padding:12px 0}}
.row{{display:grid;grid-template-columns:65px 145px 1fr 85px 85px 105px 80px 100px;gap:14px;align-items:center;text-align:right;padding:12px 0}}
.row>:nth-child(-n+3){{text-align:left}}.labels{{font-size:15px;font-weight:bold;color:#526b65;padding-top:4px}}
.plot{{display:flex;align-items:center;justify-content:end;gap:10px}}.plot b{{text-align:right;width:70px}}
.track{{height:22px;border-radius:4px;background:#edf3f0;flex:1}}.track div{{height:100%;border-radius:4px;background:#197965}}
.cpu .track div{{background:#849c95}}.mixed .track div{{background:#ca834d}}
footer{{padding-top:19px}}.finding{{font-weight:bold;font-size:20px;margin-bottom:10px}}
aside{{margin-top:20px;background:#edf5f1;padding:16px 20px;border-radius:6px;color:#36564d;font-size:17px}}
aside b{{color:#176c5e;font-size:19px}}aside p{{margin-top:4px}}
</style><main><header><div><div class="eyebrow">Atlas &nbsp; / &nbsp; Tasksmith</div>
<h1>End-to-end throughput by round</h1></div>
<div><div class="number">{title}</div><div class="detail">{subtitle}</div></div></header>
<p class="intro">Each round admits six tasks and grades 36 trials. Time runs from the previous round’s last grade to the current round’s last grade, including task revisions, retries and waits.</p>
<section><div class="row labels"><span>Round</span><span>Execution</span><span>Graded trials per hour</span><span>vs R2</span><span>Wall<br>minutes</span><span>Tasks<br>admitted/h</span><span>Peak<br>solvers</span><span>Peak<br>reviewers</span></div>
{"".join(lines)}</section>
<footer>{finding}<p class="detail">R1 has no earlier boundary. A dash means timing evidence is missing. Solver peaks count overlapping graded attempts. Reviewer peaks come from samples of active reviews.</p>
<p class="detail">Parallel rounds have GPU review records for all six admissions and all 36 grades within the corresponding jobs. Mixed rounds have partial coverage.</p>
{calibration}</footer></main></html>""".encode()


def _png(page):
    # The release job keeps Playwright in a separate environment. Pass the
    # aggregate HTML alone, with no inherited Hub credentials or network.
    script = """
import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path="/usr/bin/chromium",
        args=["--disable-dev-shm-usage", "--disable-background-networking"],
    )
    tab = browser.new_page(viewport={"width":1280, "height":1000}, offline=True)
    tab.set_content(sys.stdin.buffer.read().decode())
    assert tab.evaluate("document.documentElement.scrollWidth <= 1280")
    assert tab.evaluate("Array.from(document.querySelectorAll('.row > *')).every(x => x.scrollWidth <= x.clientWidth)")
    sys.stdout.buffer.write(tab.locator("main").screenshot(type="png"))
    browser.close()
"""
    image = subprocess.run(
        ["/tmp/browser/bin/python", "-c", script],
        input=page,
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", "HOME": "/tmp/qa-home", "LANG": "C.UTF-8"},
    ).stdout
    assert image.startswith(b"\x89PNG\r\n\x1a\n") and 3000 < len(image) < 4_000_000
    return image


def render_speed_chart(performance):
    """Return PNG and CSV bytes once at least three full rounds are frozen."""
    result = _aggregate(performance)
    if not result:
        return None
    rows, after, benchmark = result
    columns = list(rows[0])
    records = list(rows)
    if benchmark:
        columns.extend(k for k in benchmark if k not in columns)
        records.append(benchmark)
    return _png(_page(rows, after, benchmark)), csv_file(columns, records)
