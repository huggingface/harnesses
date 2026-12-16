"""Network-free interaction tests for the Space and the standalone build."""

from pathlib import Path
import json
import mimetypes
import os

import tempfile
from playwright.sync_api import sync_playwright
from pack import bundle

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "recipes.json").read_text())
RECIPES = [r for r in DATA["recipes"] if r["method"] in {"GRPO", "Async GRPO"}]
COUNT = len(RECIPES)
FAMILIES = {
    "Optimization": ["learning_rate", "steps", "grad_accum", "microbatches"],
    "Sampling": [
        "rollouts",
        "temperature",
        "thinking_mode",
        "max_staleness",
        "max_calls",
        "max_tokens_per_call",
    ],
    "LoRA": ["lora_rank", "lora_alpha", "lora_dropout"],
    "Reward shaping": ["tool_bonus", "tool_budget", "length_penalty", "length_budget"],
}


def check(browser, offline, folder):
    page = browser.new_page(viewport={"width": 1360, "height": 920})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(4000)
    if offline:
        page.context.set_offline(True)
        dest = folder / "standalone.html"
        dest.write_text(bundle())
        page.goto(dest.as_uri())
    else:

        def serve(route):
            path = route.request.url.removeprefix("https://space.test/").split("?")[0] or "index.html"
            file = ROOT / path
            if file.is_file() and file.resolve().is_relative_to(ROOT):
                route.fulfill(body=file.read_bytes(), content_type=mimetypes.guess_type(file)[0])
            else:
                errors.append("Unexpected URL " + route.request.url)
                route.abort()

        page.route("**/*", serve)
        page.goto("https://space.test/")
    page.wait_for_load_state("networkidle")
    page.wait_for_selector("#list tbody tr")
    loc = page.locator
    assert page.title() == loc(".hero h1").inner_text() == "run-radar"
    assert loc("#subtitle").inner_text() == "Harness Adapters"
    assert loc("#results-title, #legend, #heat-label, #maximum, .scale").count() == 0
    assert "recipes" not in loc("main").inner_text().lower()
    assert loc("#run-count").inner_text() == f"{COUNT} runs"

    def displayed_repos():
        return loc("#list .recipe-name").evaluate_all(
            """rows => rows.map(b=>b.getAttribute('aria-label').replace('Open run for ',''))"""
        )

    optimization = loc('#family [data-key="Optimization"]')
    assert loc("#family button").all_text_contents() == list(FAMILIES)
    assert loc("select, #download, [download]").count() == 0
    assert "json" not in loc("main").text_content().lower()
    assert "TRL preset" not in loc("#list").text_content()
    launchers = [r for r in RECIPES if r.get("launcher")]
    assert loc("#list .launch-job").all_text_contents() == ["Launch Job"] * len(launchers)
    assert loc('#list td[data-field="library"] .launch-job').count() == len(launchers)
    for recipe in launchers:
        badge = page.get_by_role("button", name="Launch Job for " + recipe["repo"], exact=True)
        badge.click()
        assert loc("#detail-title").inner_text() == recipe["repo"].split("/")[-1]
        assert loc(".launcher[open] .command").is_visible()
        assert recipe["launcher"]["preset"] in loc(".command").inner_text()
        assert "paid HF Job" in loc(".launcher").inner_text()
        page.keyboard.press("Escape")
    assert loc(".plot, #matrix, #groups, .heat").count() == 0
    assert loc("#results table").count() == 1

    def verify_heatmap(expected_fields):
        actual_fields = loc("#list thead th[data-field]").evaluate_all(
            "hs=>hs.slice(4).map(h=>h.dataset.field)"
        )
        assert actual_fields == expected_fields
        cells = loc("#list tbody tr").evaluate_all("""rows => rows.map(row =>
            [...row.querySelectorAll('td[data-label]')].map(td => {
                const b = td.querySelector('.setting');
                if (!b) return [td.textContent,null,null];
                return [b.textContent, Number(b.dataset.heat), getComputedStyle(b).backgroundColor];
            }))""")
        assert len(cells) == len(RECIPES)
        palette = {}
        for r, row in zip(RECIPES, cells, strict=True):
            for key, (text, count, color) in zip(expected_fields, row, strict=True):
                value = r["parameters"].get(key)
                if value is None:
                    assert (text, count, color) == ("—", None, None)
                    continue
                if isinstance(value, str):
                    assert text == value
                else:
                    assert float(text.replace(",", "")) == value
                assert count == sum(item["parameters"].get(key) == value for item in RECIPES)
                assert color not in ("transparent", "rgba(0, 0, 0, 0)")
                assert palette.setdefault(count, color) == color
        assert len(set(palette.values())) == len(palette) > 1

    default = [
        "learning_rate",
        "steps",
        "rollouts",
        "temperature",
        "thinking_mode",
        "lora_rank",
        "lora_alpha",
    ]
    verify_heatmap(default)
    page.evaluate("window.scrollTo(0,800)")
    page.wait_for_function(
        "() => Math.abs(document.querySelector('#list thead').getBoundingClientRect().top) < 1"
    )
    page.evaluate("window.scrollTo(0,0)")
    column_menu = loc("#columns summary")
    column_menu.click()
    assert optimization.get_attribute("aria-pressed") == "true"
    optimization.press("ArrowRight")
    assert loc("#family [aria-pressed=true]").inner_text() == "Sampling"
    page.keyboard.press("Home")
    assert optimization.get_attribute("aria-pressed") == "true"
    for family, keys in FAMILIES.items():
        loc(f'#family [data-key="{family}"]').click()
        assert loc("#settings input").evaluate_all("inputs=>inputs.map(i=>i.value)") == keys
        for box in loc("#settings input").all():
            if not box.is_checked():
                box.check()
    loc("#done").click()
    verify_heatmap([field for keys in FAMILIES.values() for field in keys])
    assert loc(".list").evaluate(
        "el=>el.scrollWidth>el.clientWidth && getComputedStyle(el).overflowX==='auto'"
    )
    zero = loc('#list td[data-field="lora_dropout"] .setting').filter(has_text="0").first
    assert zero.inner_text() == "0"
    zero.click()
    assert int(loc("#total").inner_text()) == sum(r["parameters"]["lora_dropout"] == 0 for r in RECIPES)
    column_menu.click()
    loc("#defaults").click()
    assert loc("#clear").is_hidden()
    page.keyboard.press("Escape")
    assert loc("#columns[open]").count() == 0
    verify_heatmap(default)

    page.evaluate("document.fonts.ready")
    assert page.evaluate("""() => ['Chewy', 'IBM Plex Mono', 'Source Sans 3'].every(family =>
        [...document.fonts].some(font => font.family.replaceAll('"', '') === family && font.status === 'loaded'))""")
    assert loc(".hero img").evaluate("img => img.complete && img.naturalWidth === 200")
    assert loc("header nav, #about, [data-sort=method]").count() == 0
    assert loc('[data-sort="library"]').inner_text() == "Library"
    libraries = [r["library"] for r in RECIPES]
    library_cells = loc('#list tbody [data-field="library"] .identity')
    assert library_cells.all_text_contents() == libraries
    assert library_cells.evaluate_all("""async cells => {
        await Promise.all(cells.map(cell => cell.querySelector('img').decode()));
        return cells.every(cell => {
            const name = cell.textContent.toLowerCase();
            const ext = {trl:'webp', pytorch:'webp', tinker:'svg', halo:'png', skyrl:'png'}[name];
            const file = 'official-' + name + '.' + ext;
            const img = cell.querySelector('img');
            return img.naturalWidth && img.getAttribute('src') === (window.recipeIcons?.[file] || 'icons/' + file);
        });
    }""")
    assert loc("#list tbody tr").count() == COUNT
    assert {r["method"] for r in RECIPES} == {"Async GRPO", "GRPO"}
    assert displayed_repos() == [r["repo"] for r in RECIPES]
    assert loc('#query, input[type="search"], .search').count() == 0
    frameworks = loc("#results .switch#frameworks")
    all_frameworks = frameworks.locator('[data-key="all"]')
    assert frameworks.get_attribute("aria-label") == "Filter runs by framework"
    assert frameworks.locator("button").all_text_contents() == ["All frameworks", *dict.fromkeys(libraries)]
    assert all_frameworks.get_attribute("aria-pressed") == "true"
    all_frameworks.press("ArrowRight")
    assert frameworks.locator("[aria-pressed=true]").inner_text() == "TRL"
    page.keyboard.press("End")
    assert frameworks.locator("[aria-pressed=true]").inner_text() == "SkyRL"
    page.keyboard.press("ArrowRight")
    assert all_frameworks.get_attribute("aria-pressed") == "true"
    for library in dict.fromkeys(libraries):
        frameworks.locator(f'[data-key="{library}"]').click()
        assert frameworks.locator("[aria-pressed=true]").inner_text() == library
        assert library_cells.all_text_contents() == [library] * libraries.count(library)
        assert displayed_repos() == [r["repo"] for r in RECIPES if r["library"] == library]
        assert int(loc("#total").inner_text()) == libraries.count(library)
    all_frameworks.click()
    assert displayed_repos() == [r["repo"] for r in RECIPES]

    def choose(key, value):
        loc(f"#{key}-filter summary").click()
        loc(f'#{key}-filter [data-value="{value}"]').click()
        assert loc(f"#{key}-filter[open]").count() == 0
        assert loc(f"#{key}-filter [aria-pressed=true]").get_attribute("data-value") == value

    for key in ["base", "harness"]:
        names = {r[key] for r in RECIPES}
        assert loc(f"#{key}-filter button").count() == len(names) + 1
        for value in sorted(names):
            choose(key, value)
            assert displayed_repos() == [r["repo"] for r in RECIPES if r[key] == value]
        choose(key, "")

    def size(r):
        return DATA["model_sizes"][r["base"]]["parameters"]

    def label(total):
        return f"{total / 1e9:.1f}".removesuffix(".0") + "B"

    sizes = sorted({size(r) for r in RECIPES})
    bases = {r["base"] for r in RECIPES}
    assert {r["base"] for r in RECIPES[: len(bases)]} == bases
    assert loc('#list tbody [data-field="size"]').all_text_contents() == [label(size(r)) for r in RECIPES]
    for base in bases:
        option = loc(f'#base-filter [data-value="{base}"] .option-size')
        assert option.text_content() == label(DATA["model_sizes"][base]["parameters"])
    low, high = loc("#size-min"), loc("#size-max")
    assert loc("#size-summary").inner_text() == f"{label(sizes[0])} – {label(sizes[-1])}"
    assert loc("#reset-size").is_hidden()
    track = loc(".size-slider")
    track.click()
    assert 0 < len(displayed_repos()) < COUNT
    loc("#reset-size").click()
    low.press("ArrowRight")
    high.press("ArrowLeft")
    subset = [r for r in RECIPES if sizes[1] <= size(r) <= sizes[-2]]
    assert displayed_repos() == [r["repo"] for r in subset]
    assert int(loc('#base-filter [data-value=""] small').text_content()) == len(subset)
    high.press("Home")
    assert high.input_value() == low.input_value() == "1"
    assert loc("#size-summary").inner_text() == label(sizes[1])
    assert displayed_repos() == [r["repo"] for r in RECIPES if size(r) == sizes[1]]
    assert low.get_attribute("aria-valuetext") == f"{sizes[1]:,} base model parameters"
    low.press("End")
    assert low.input_value() == high.input_value() == "1"
    choose("harness", "Pi")
    frameworks.locator('[data-key="TRL"]').click()
    assert loc("#list .recipe-name").inner_text() == "Nanbeige4.3-3B-pi-adapted"
    assert loc("#run-count").inner_text() == "1 run"
    loc("#reset-size").click()
    assert displayed_repos() == [r["repo"] for r in RECIPES if r["library"] == "TRL" and r["harness"] == "Pi"]
    low.press("End")
    choose("base", "LiquidAI/LFM3-1.7B")
    assert loc("#empty").is_visible()
    loc("#empty button").click()
    assert displayed_repos() == [r["repo"] for r in RECIPES]
    assert loc("#reset-size").is_hidden()

    loc("#base-filter summary").press("ArrowDown")
    assert loc("#base-filter button:focus").get_attribute("data-value") == ""
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")
    assert loc("#base-filter summary").inner_text() == "gemma-4-12B-it"
    choose("base", "thinkingmachines/Inkling-2-Mini")
    loc("#harness-filter summary").press("Enter")
    page.keyboard.press("Escape")
    assert loc("#harness-filter[open]").count() == 0
    assert loc("#harness-filter summary:focus").count() == 1
    loc("#columns summary").click()
    loc("#run-count").click()
    assert loc(".menu[open]").count() == 0
    assert loc("#list tbody tr").count() == 10
    cell = loc('#list td[data-field="learning_rate"] .setting').first
    assert cell.inner_text() == "2e-5"
    assert cell.get_attribute("data-heat") == "23"
    color = cell.evaluate("b=>getComputedStyle(b).backgroundColor")
    cell.hover()
    assert f"23 of {COUNT} runs" in cell.get_attribute("title")
    assert cell.get_attribute("aria-label") == cell.get_attribute("title")
    cell.click()
    matches = [
        r
        for r in RECIPES
        if r["base"] == "thinkingmachines/Inkling-2-Mini" and r["parameters"].get("learning_rate") == 2e-5
    ]
    assert len(matches) == 9
    assert displayed_repos() == [r["repo"] for r in matches]
    assert {r["method"] for r in matches} == {"GRPO", "Async GRPO"}
    assert loc("#clear").inner_text().startswith("Learning rate 2e-5")
    frameworks.locator('[data-key="SkyRL"]').click()
    assert displayed_repos() == [r["repo"] for r in matches if r["library"] == "SkyRL"]
    assert cell.get_attribute("aria-pressed") == "true" and cell.get_attribute("data-heat") == "23"
    assert cell.evaluate("b=>getComputedStyle(b).backgroundColor") == color
    frameworks.locator('[data-key="Tinker"]').click()
    assert loc("#empty").is_visible() and not displayed_repos()
    assert loc("#total").inner_text() == "0"
    loc("#empty button").click()
    assert all_frameworks.get_attribute("aria-pressed") == "true"
    assert displayed_repos() == [r["repo"] for r in matches]
    frameworks.locator('[data-key="TRL"]').click()
    assert loc("#list .launch-job").count() == len(launchers)
    choose("harness", "Pi")
    assert displayed_repos() == [r["repo"] for r in matches if r["library"] == "TRL" and r["harness"] == "Pi"]
    loc("#list .recipe-name").first.click()
    assert loc("#detail-title").inner_text() == "Inkling-2-Mini-pi-adapted"
    opened = loc(".fields details[open]")
    assert "Learning rate" in opened.inner_text()
    assert opened.locator("a").get_attribute("href").endswith("/README.md#L408")
    assert loc('#details a[href$="/datasets/harness-hub/UltraTerminal"]').count() == 1
    loc(".fields summary").filter(has_text="LoRA rank").click()
    assert loc("#details .quote a[href*='adapter_config']").first.inner_text().startswith("Adapter config")
    page.keyboard.press("Escape")
    loc("#clear").click()
    assert loc("#list tbody tr").count() == 2
    choose("harness", "Beaker")
    assert loc("#empty").is_visible()
    loc("#empty button").click()
    assert loc("#list tbody tr").count() == COUNT

    frameworks.locator('[data-key="Tinker"]').click()
    loc('#list [data-field="thinking_mode"] .setting').click()
    all_frameworks.click()
    assert library_cells.all_text_contents() == ["Tinker"]
    loc("#list .recipe-name").click()
    assert "Thinking mode" in opened.inner_text()
    assert opened.locator("a").get_attribute("href").endswith("/training_config.json#L15")
    page.keyboard.press("Escape")
    loc("#clear").click()
    loc('#list [data-field="thinking_mode"] .setting').filter(has_text="high").first.click()
    assert int(loc("#total").inner_text()) == 6
    loc("#list .recipe-name").filter(has_text="Inkling-2-Mini-opencode-adapted").click()
    refs = opened.locator("a").evaluate_all("links=>links.map(a=>a.href)")
    assert (
        len(refs) == 2 and refs[0].endswith("/README.md#L268") and refs[1].endswith("/train_hf_jobs.sh#L39")
    )
    page.keyboard.press("Escape")
    loc("#clear").click()
    for descending in (False, True):
        loc('[data-sort="size"]').click()
        assert displayed_repos() == [r["repo"] for r in sorted(RECIPES, key=size, reverse=descending)]
    loc('[data-sort="thinking_mode"]').click()
    assert loc('#list tbody tr:first-child [data-field="thinking_mode"]').inner_text() == "none"
    loc('[data-sort="thinking_mode"]').click()
    assert loc('#list tbody tr:first-child [data-field="thinking_mode"]').inner_text() == "xhigh"

    loc('[data-sort="library"]').click()
    assert library_cells.all_text_contents() == sorted(libraries, key=str.casefold)
    loc('[data-sort="library"]').click()
    assert library_cells.all_text_contents() == sorted(libraries, key=str.casefold, reverse=True)
    frameworks.locator('[data-key="Tinker"]').click()
    assert library_cells.all_text_contents() == ["Tinker"]
    all_frameworks.click()
    assert library_cells.all_text_contents() == sorted(libraries, key=str.casefold, reverse=True)
    loc('[data-sort="steps"]').click()
    assert loc("#list tbody tr").first.locator('[data-field="steps"]').inner_text() == "1"
    loc('[data-sort="steps"]').click()
    assert loc("#list tbody tr").first.locator('[data-field="steps"]').inner_text() == "400"
    assert loc("#list tbody tr").last.locator('[data-field="steps"]').inner_text() == "—"
    for r in RECIPES:
        name = "Open run for " + r["repo"]
        page.get_by_role("button", name=name, exact=True).click()
        detail = loc("#content").text_content().lower()
        assert "json" not in detail and "use the trl preset" not in detail
        assert loc("#details .actions, #details a").filter(has_text="Model card").count() == 0
        expected = r["method"] + (" · " + r["library"] if r.get("library") else "")
        assert loc(".meta").evaluate("el => el.lastChild.textContent") == expected
        assert loc(".model-size a").get_attribute("href") == DATA["model_sizes"][r["base"]]["url"]
        assert f"{size(r):,}" in loc(".model-size").inner_text()
        config_url = r["sources"][r["config"]]["url"]
        assert loc('.fields a[href="' + config_url + '"]').count() == 1
        assert loc(".fields").first.locator("details").count() == len(r["parameters"]) + 1
        mode = r["parameters"].get("thinking_mode")
        mode_field = loc(".fields summary").filter(has_text="Thinking mode")
        assert mode_field.count() == int(mode is not None)
        if mode is not None:
            assert mode_field.locator("code").inner_text() == mode
        assert loc(".launcher").count() == int("launcher" in r)
        if "launcher" in r:
            assert loc(".launcher[open]").count() == 0
            assert loc(".launcher summary").inner_text().startswith("Launch Job")
            loc(".launcher summary").click()
            assert "paid HF Job" in loc(".launcher").inner_text()
            assert loc(".launcher button").inner_text() == "Copy command"
            cmd = loc(".command").inner_text()
            assert r["launcher"]["revision"] in cmd and r["launcher"]["preset"] in cmd
            if os.environ.get("RECIPE_CHECK_OUTPUT"):
                (Path(os.environ["RECIPE_CHECK_OUTPUT"]) / (r["launcher"]["preset"] + ".sh")).write_text(cmd)
        loc(".close").click()
    for w in (1360, 1241, 1150, 1061, 1060, 1021, 920, 861, 860, 800, 781, 780, 720, 490, 390, 360, 320):
        page.set_viewport_size({"width": w, "height": 780})
        issues = page.evaluate("""() => [...document.querySelectorAll(
            'body, .hero h1, .filters, .size-label, #frameworks, .list, .list th, .list td, .list button, .menu summary'
            )].filter(m => m.scrollWidth > m.clientWidth+1).map(m => [m.className,m.textContent.slice(0,15)])""")
        assert not issues, (w, issues[:3])
        assert loc(".setting").first.is_visible()
    choose("base", "thinkingmachines/Inkling-2-Mini")
    choose("harness", "OpenCode")
    frameworks.locator('[data-key="Tinker"]').click()
    assert library_cells.is_visible() and library_cells.inner_text() == "Tinker"
    assert library_cells.locator("img").is_visible()
    column_menu.click()
    loc('#family [data-key="Sampling"]').click()
    loc('#settings [value="max_tokens_per_call"]').check()
    loc("#done").click()
    assert loc('#list [data-field="max_tokens_per_call"] .setting').inner_text() == "32,768"
    loc('#list [data-field="thinking_mode"] .setting').click()
    loc("#list .recipe-name").click()
    assert loc("#details").is_visible()
    assert loc("#details").evaluate("d => d.scrollWidth <= d.clientWidth")
    page.keyboard.press("Escape")
    loc("#reset").click()
    assert loc("#list tbody tr").count() == COUNT
    assert loc("#clear").is_hidden()

    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        for mode in [False, True]:
            check(browser, mode, Path(tmp))
            print("Passed standalone checks" if mode else "Passed static Space checks")
        browser.close()
