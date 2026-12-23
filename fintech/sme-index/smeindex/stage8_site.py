"""Stage 8: build the interactive page in docs/ for GitHub Pages"""
import json
import shutil

from . import config as C

DOCS = C.ROOT / "docs"
SOURCES = ["index_series", "calendar_tests", "noise_decomposition", "abs_correlations"]


def run() -> dict:
    # Same data files as the Claude page, rows only (the code that made them lives in this repo)
    data = {name: json.loads((C.OUT / "dashboard" / f"{name}.json").read_text())["rows"] for name in SOURCES}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")   # can't close the script tag early
    page = (C.ROOT / "site" / "template.html").read_text().replace("/*DATA*/", blob)

    (DOCS / "fonts").mkdir(parents=True, exist_ok=True)
    (DOCS / "index.html").write_text(page)
    for f in (C.ROOT / "assets" / "fonts").iterdir():
        shutil.copy(f, DOCS / "fonts" / f.name)
    # d3 is bundled so the page works without any outside server
    for f in (C.ROOT / "assets" / "js").iterdir():
        shutil.copy(f, DOCS / f.name)
    (DOCS / ".nojekyll").write_text("")   # serve the folder as plain files
    return {"page": "docs/index.html", "bytes": len(page.encode())}
