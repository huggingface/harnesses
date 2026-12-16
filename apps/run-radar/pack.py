"""Write a standalone copy of the static Space that also works offline."""

import argparse
import base64
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def bundle():
    template = (ROOT / "index.html").read_text()
    css = (ROOT / "style.css").read_text()
    fonts = ROOT / "fonts"
    for font in sorted(fonts.glob("*.woff2")):
        uri = "data:font/woff2;base64," + base64.b64encode(font.read_bytes()).decode()
        css = css.replace("fonts/" + font.name, uri)
    for notice in sorted(fonts.glob("*-LICENSE.txt")):
        css += f"\n/* {notice.stem}\n{notice.read_text()}\n*/\n"
    js = (ROOT / "app.js").read_text()
    snapshot = json.loads((ROOT / "recipes.json").read_text())
    data = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    template = template.replace('<link rel="stylesheet" href="style.css">', "<style>" + css + "</style>")
    template = template.replace('<script defer src="app.js"></script>', "")
    types = {".svg": "svg+xml", ".png": "png", ".webp": "webp"}
    icons = {}
    for icon in sorted((ROOT / "icons").iterdir()):
        if icon.suffix in types:
            uri = (
                "data:image/" + types[icon.suffix] + ";base64," + base64.b64encode(icon.read_bytes()).decode()
            )
            if "icons/" + icon.name in template:
                template = template.replace("icons/" + icon.name, uri)
            else:
                icons[icon.name] = uri
    script = f"window.recipeSnapshot={data};\nwindow.recipeIcons={json.dumps(icons)};\n{js}"
    return template.replace("</body>", f"<script>{script}</script></body>")


def package(destination, html):
    # Keep local caches (including the original cards) out of the Space.
    source = destination / "source"
    source.mkdir(parents=True, exist_ok=True)
    (destination / "index.html").write_text(html)
    card = ROOT if (ROOT / "README.md").exists() else ROOT.parent
    shutil.copyfile(card / "README.md", destination / "README.md")
    # Replace the template stylesheet created with an empty static Space.
    (destination / "style.css").write_text(
        (ROOT / "style.css").read_text().replace("fonts/", "source/fonts/")
    )
    for name in (
        "index.html",
        "app.js",
        "style.css",
        "recipes.json",
        "catalog.json",
        "base_models.json",
        "proposals.json",
        "extract_recipes.py",
        "pack.py",
        "suggest.py",
        "check_space.py",
        "test_recipes.py",
    ):
        shutil.copyfile(ROOT / name, source / name)
    for directory, patterns in (
        ("icons", ("*.png", "*.svg", "*.webp")),
        ("fonts", ("*.woff2", "*-LICENSE.txt")),
    ):
        target = source / directory
        target.mkdir(exist_ok=True)
        for pattern in patterns:
            for asset in (ROOT / directory).glob(pattern):
                shutil.copyfile(asset, target / asset.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--space", type=Path, help="Also stage a Space with the editable source")
    args = cli.parse_args()
    html = bundle()
    args.destination.write_text(html)
    if args.space:
        package(args.space, html)
