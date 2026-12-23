"""
Build the interactive results page: docs/index.html (for GitHub Pages).

Reads the outputs of steps 4-7 and writes them into site/template.html as one data
block, so the page works on its own with no server. Run after the pipeline:

    python build_site.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
DOCS = Path("docs")
SPEEDS = ["very fast", "fast", "medium", "slow", "very slow"]


def main() -> None:
    d = pd.read_csv(OUT / "pnl_daily.csv", parse_dates=["date"], index_col="date").dropna()
    blends = pd.read_csv(OUT / "blend_daily.csv", parse_dates=["date"], index_col="date")
    periods = pd.read_csv(OUT / "attribution_periods.csv")
    cls = pd.read_csv(OUT / "attribution_class.csv")
    by_year = pd.read_csv(OUT / "returns_by_year.csv", index_col="year")
    worst = pd.read_csv(OUT / "worst_drawdowns.csv", index_col=0)
    blend_sum = pd.read_csv(OUT / "blend_summary.csv", index_col=0)
    today = pd.read_csv(OUT / "positions_today.csv", index_col="market")
    sig = pd.read_csv(OUT / "signals_summary.csv", index_col=0)

    # Daily gross and cost per speed, so the page can re-price costs (the cost slider)
    daily = {"dates": [x.strftime("%Y-%m-%d") for x in d.index],
             "gross": {s: np.round(d[f"{s}|gross"].to_numpy() * 1e4, 3).tolist() for s in SPEEDS},   # basis points
             "cost": {s: np.round(d[f"{s}|cost"].to_numpy() * 1e4, 3).tolist() for s in SPEEDS}}
    b = blends.reindex(d.index)
    daily["blends"] = {c: [None if np.isnan(v) else round(v * 1e4, 3) for v in b[c].to_numpy()] for c in blends}

    # Growth of $1 (net of costs), sampled weekly, for the line chart
    weekly = (1 + d[[f"{s}|net" for s in SPEEDS]]).cumprod().resample("W-FRI").last()
    growth = {"dates": [x.strftime("%Y-%m-%d") for x in weekly.index],
              **{s: np.round(weekly[f"{s}|net"].to_numpy(), 4).tolist() for s in SPEEDS}}
    costs = {s: round(float(d[f"{s}|cost"].mean() * 252 * 100), 2) for s in SPEEDS}

    morning = pd.read_csv(OUT / "morning_markets.csv", index_col="market")
    gauge = pd.read_csv(OUT / "morning_gauge.csv", index_col=0)["value"].to_dict()
    changes = pd.read_csv(OUT / "morning_changes.csv").fillna("")
    warn = pd.read_csv(OUT / "warning_overlay.csv", index_col=0)

    data = {
        "morning": [{"market": k, **{c: (None if (isinstance(v, float) and np.isnan(v)) else v) for c, v in r.items()}}
                    for k, r in morning.iterrows()],
        "gauge": gauge, "changes": changes.to_dict(orient="records"),
        "warning": [{"rule": k, **{c: round(float(v), 2) for c, v in r.items()}} for k, r in warn.iterrows()],
        "growth": growth, "costs": costs,
        "periods": periods.round(3).to_dict(orient="records"),
        "classes": cls.round(2).to_dict(orient="records"),
        "by_year": {"years": by_year.index.tolist(), **{s: by_year[s].tolist() for s in SPEEDS}},
        "worst": [{"speed": s, **{k: str(v) for k, v in worst.loc[s].items()}} for s in SPEEDS],
        "blends": [{"blend": k, **{c: round(float(v), 3) for c, v in r.items()}} for k, r in blend_sum.iterrows()],
        "today": [{"market": k, **{c: (round(v, 3) if isinstance(v, float) else v) for c, v in r.items()}}
                  for k, r in today.iterrows()],
        "holding": {s: round(float(sig.loc[s, "avg days held"]), 1) for s in SPEEDS},
        # average return a year before and after costs, full sample
        "long": {s: {"gross": round(float(d[f"{s}|gross"].mean() * 252 * 100), 2),
                     "net": round(float(d[f"{s}|net"].mean() * 252 * 100), 2)} for s in SPEEDS},
        "last_day": f"{d.index[-1]:%d %b %Y}",
    }
    html = Path("site/template.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html)
    print(f"Wrote docs/index.html ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
