"""Stage 7: export pipeline results as JSON data files for the interactive page.

Each file is {rows, meta}; meta carries the code that produced the numbers,
read from disk, so readers can check and rerun it.
"""
import json
from pathlib import Path

import pandas as pd

from . import config as C

PKG = Path(__file__).resolve().parent
LABELS = {"national": "National", "small": "Small business", "established": "Established business",
          "corporate": "Corporate", "nsw": "New South Wales", "vic": "Victoria", "qld": "Queensland",
          "wa": "Western Australia", "sa": "South Australia", "construction": "Construction",
          "retail": "Retail trade", "accommodation_food": "Accommodation and food services",
          "rental_real_estate": "Rental, hiring and real estate", "transport": "Transport, postal and warehousing",
          "manufacturing": "Manufacturing", "professional": "Professional, scientific and technical"}
GROUP = {"national": "National", **{s: "Size" for s in C.SEGMENTS["size"]},
         **{s: "State" for s in C.SEGMENTS["state"]}, **{s: "Industry" for s in C.SEGMENTS["industry"]}}


def _code(*files):
    return [{"label": f, "value": (PKG / f).read_text(), "type": "code", "lang": "python"} for f in files]


def _write(name, rows, meta):
    path = C.OUT / "dashboard" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False))
    return path


def run() -> dict:
    raw = pd.read_csv(C.PROCESSED / "index_panel.csv", index_col=0, parse_dates=True)
    adj = pd.read_csv(C.PROCESSED / "index_calendar_adjusted.csv", index_col=0, parse_dates=True)
    abs_ = pd.read_csv(C.PROCESSED / "abs_series.csv", index_col=0, parse_dates=True)
    summary = json.loads((C.OUT / "summary.json").read_text())
    src = {"label": "Data", "value": "Shift SME Economy Index chart data, shift.com.au/sme-economy-index/ "
           "(Nov 2026 release) and /methodology/, extracted 17 Dec 2026"}

    rows = []
    for col in raw.columns:
        for d in raw.index:
            rows.append({"date": d.strftime("%Y-%m-%d"), "series": col, "label": LABELS[col],
                         "group": GROUP[col],
                         "published": round(float(raw.at[d, col]), 2),
                         "calendar_adjusted": round(float(adj.at[d, col]), 2),
                         "calendar_effect": round(float(raw.at[d, col] - adj.at[d, col]), 2),
                         "assumed_share": 1.0 if col == "national" else C.CELL_SHARE[col]})
    files = [_write("index_series", rows, [src, {"label": "Assumed cell shares",
                    "value": "Share of the national sample in each segment: ASSUMED, Shift does not publish counts"},
                    *_code("stage2_calendar.py", "config.py")])]

    cal = summary["2_calendar"]
    cal_rows = [{"definition": k, **v} for k, v in cal["variant_tests"].items()]
    files.append(_write("calendar_tests", cal_rows, [src, *_code("stage2_calendar.py")]))

    d = summary["4_trend"]["noise_decomposition"]
    dec_rows = [{"part": "Calendar (weekday mix)", "share": d["share_calendar"]},
                {"part": "Everything else, incl. real change", "share": d["share_other"]},
                {"part": "Sampling error (assumed sample)", "share": d["share_sampling"]}]
    files.append(_write("noise_decomposition", dec_rows, [src, *_code("stage4_trend.py", "stage3_sampling.py")]))

    abs_rows = []
    for k, v in summary["5_abs"].items():
        a, period, version = k.split("|")
        abs_rows.append({"abs_series": a, "period": period, "version": version, **v})
    files.append(_write("abs_correlations", abs_rows,
                        [src, {"label": "ABS series", "value": "As shown on Shift's methodology page: "
                               "ABS HSI discretionary (6-month SAAR), ABS Labour Force hours worked (3-month SAAR)"},
                         *_code("stage5_abs.py")]))
    return {"files": [p.name for p in files], "index_rows": len(rows)}
