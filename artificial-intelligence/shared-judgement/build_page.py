"""Builds docs/index.html from the outputs.   python build_page.py"""
import base64
import json
from pathlib import Path

r = {k: json.loads(Path(f"outputs/{k}.json").read_text()) for k in ("ask", "drift", "fraud")}
r["drift"]["weeks"] = [round(w) for w in r["drift"]["weeks"]]
a, d, f = r["ask"], r["drift"], r["fraud"]                      # what the page says in words
assert all(0.045 <= w <= 0.052 for w in a["wrong"]) and max(a["act"][5:]) - a["act"][4] < 0.03
assert abs(d["false_alarm"][0] - d["false_alarm"][1]) < 0.02 and 0.45 < d["extra_mistakes"][0] / d["extra_mistakes"][1] < 0.55
fonts = "".join(f"@font-face{{font-family:'IBM Plex Sans';font-weight:{w};font-display:swap;src:url(data:font/woff2;base64,{base64.b64encode(Path(f'site/ibm-plex-sans-{w}.woff2').read_bytes()).decode()}) format('woff2')}}" for w in (400, 500, 600))
h = Path("site/page.html").read_text().replace("__FONTS__", fonts).replace("__DATA__", json.dumps({"res": r, "demo": json.loads(Path("outputs/demo.json").read_text())}, separators=(",", ":")))
Path("docs/index.html").write_text(h)
print(len(h) // 1024, "KB")
