"""Put outputs/site_data.json into site/template.html and write docs/index.html (GitHub Pages)."""
import json
from pathlib import Path

data = json.loads(Path("outputs/site_data.json").read_text())
keep = ["monthly", "years", "regimes", "updown", "scorecard", "trades", "vix", "preopen"]
blob = json.dumps({k: data[k] for k in keep}, separators=(",", ":")).replace("</", "<\\/")
html = Path("site/template.html").read_text().replace("/*DATA*/null", blob)
Path("docs").mkdir(exist_ok=True)
Path("docs/index.html").write_text(html)
print("wrote docs/index.html", len(html) // 1024, "KB")
