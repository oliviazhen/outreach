"""Builds docs/index.html from outputs/model.json.   python build_page.py"""
import base64
import json
from pathlib import Path

import pandas as pd

d = json.loads(Path("outputs/model.json").read_text())
assert round(d["practice"], 2) == round(d["practice_length"], 2) and sum(x["wrong"] for x in d["inbox"]) == 2      # said on the page
assert all(i < 4 for i, x in enumerate(sorted(d["inbox"], key=lambda x: -x["risk"])) if x["wrong"]) and d["signs"]["bad_sum"]["wrong"] == 100
t = pd.read_csv("outputs/locked.csv")
for key, by in (("order", "risk"), ("order_length", "length")):
    d[key] = "".join("1" if w else "0" for w in t.sort_values(by, ascending=False, kind="stable")["wrong"])
d["inbox"] = [{k: v for k, v in x.items() if k != "hedges"} for x in d["inbox"]]
lo, hi = (round(x * 100) for x in d["band"][5])
fonts = "".join(f"@font-face{{font-family:'Instrument Sans';font-weight:{w};font-display:swap;src:url(data:font/woff2;base64,{base64.b64encode(Path(f'site/instrument-sans-{w}.woff2').read_bytes()).decode()}) format('woff2')}}" for w in (400, 500, 600))
h = Path("site/page.html").read_text()
for k, v in {"__FONTS__": fonts, "__DATA__": json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"), "__CHECK__": Path("site/check.js").read_text(), "__TESTED__": str(d["tested"]), "__MISTAKES__": str(d["mistakes"]), "__LO__": str(lo), "__HI__": str(hi)}.items():
    h = h.replace(k, v)
Path("docs/index.html").write_text(h)
print(len(h) // 1024, "KB")
