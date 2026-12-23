"""
Step 9: the morning check, what a trader reads before the open.

    1. Each market: the slow trend's direction, whether fast signals disagree today, and
       what happened in THAT market after similar disagreement in the past -> hold or review
    2. Drawdown gauge: how deep the slow strategy is below its peak, against its own history
    3. What changed since yesterday: slow trends that flipped, disagreements that started or ended

Built on step 8's finding: disagreement did not predict losses, so the default answer is
"hold", and the per-market history shows the evidence for each call.

Input  : data_clean/returns.csv, vol.csv, signals.csv, markets.csv; outputs/pnl_daily.csv
Output : outputs/morning_markets.csv, morning_gauge.csv, morning_changes.csv

Run from the project folder:  python 9_morning.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
HOLD_IF = 0.5          # hold if the slow trend made money after at least half of similar past days


def _step(file):
    spec = importlib.util.spec_from_file_location(file.split(".")[0][2:], file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


warning = _step("8_warning.py")


def level(c: float) -> str:
    return "none" if c == 0 else "mild" if c <= 1 else "strong"


def market_check(S, c, fwd, names) -> pd.DataFrame:
    """Key idea: judge today's disagreement against the same market's own history."""
    last = c.index[c.notna().any(axis=1)][-1]
    rows = []
    for m in c.columns:
        today_c, slow = c.loc[last, m], S["very slow"].loc[last, m]
        lv = level(today_c)
        past = {"none": c[m] == 0, "mild": (c[m] > 0) & (c[m] <= 1), "strong": c[m] > 1}[lv]
        out = fwd[m].where(past).dropna()                       # outcomes after similar days in this market
        hit = float((out > 0).mean()) if len(out) else np.nan
        rows.append({"market": m, "name": names.loc[m, "name"], "asset class": names.loc[m, "asset_class"],
                     "slow trend": "long" if slow > 0 else "short", "slow signal": round(float(slow), 2),
                     "fast signal": round(float((S["very fast"].loc[last, m] + S["fast"].loc[last, m]) / 2), 2),
                     "disagreement": lv, "similar past days": len(out),
                     "slow trend right after %": round(100 * hit, 0),
                     "avg next month (risk units)": round(float(out.mean()), 2) if len(out) else np.nan,
                     "call": "hold" if lv == "none" or hit >= HOLD_IF else "review"})
    return pd.DataFrame(rows).set_index("market"), last


def gauge(net: pd.Series) -> dict:
    """Key idea: put today's drawdown in context, normal (hold) or unusual (review)."""
    curve = (1 + net).cumprod(); dd = curve / curve.cummax() - 1
    now = dd.iloc[-1]
    peak = curve.loc[:dd.index[-1]].idxmax()
    return {"current drawdown %": round(100 * now, 1),
            "worse than % of days": round(100 * (dd > now).mean(), 0),
            "worst ever %": round(100 * dd.min(), 1),
            "worst ever date": str(dd.idxmin().date()),
            "peak date": str(peak.date()),
            "trading days since peak": int((dd.index > peak).sum())}


def changes(S, c, names) -> pd.DataFrame:
    days = c.index[c.notna().any(axis=1)][-2:]
    y, t = days
    rows = []
    for m in c.columns:
        n = names.loc[m, "name"]
        if np.sign(S["very slow"].loc[y, m]) != np.sign(S["very slow"].loc[t, m]):
            rows.append({"market": n, "change": f"slow trend flipped to {'long' if S['very slow'].loc[t, m] > 0 else 'short'}"})
        a, b = level(c.loc[y, m]), level(c.loc[t, m])
        if a != b:
            rows.append({"market": n, "change": f"disagreement {a} -> {b}"})
    return pd.DataFrame(rows, columns=["market", "change"])


def main():
    ret, vol, names, S, _ = warning.load()
    c = warning.conflict(S)
    fwd = warning.forward_trend_return(ret, vol, S)
    net = pd.read_csv(OUT / "pnl_daily.csv", parse_dates=["date"], index_col="date")["very slow|net"].dropna()

    markets, last = market_check(S, c, fwd, names)
    g = gauge(net)
    ch = changes(S, c, names)

    assert len(markets) == len(names), "a market is missing"
    assert markets["similar past days"].min() > 30, "too little history behind a call"
    assert -100 < g["current drawdown %"] <= 0

    pd.set_option("display.width", 170)
    print(f"MORNING CHECK · signals at the {last.date()} close\n")
    print(markets.drop(columns=["market"], errors="ignore").to_string())
    print(f"\nDrawdown gauge (very slow): {g['current drawdown %']}% below the {g['peak date']} peak, "
          f"worse than {g['worse than % of days']:.0f}% of days since 2008; worst ever {g['worst ever %']}% ({g['worst ever date']})")
    print("\nChanged since yesterday:" + ("" if len(ch) else " nothing"))
    if len(ch):
        print(ch.to_string(index=False))

    markets.to_csv(OUT / "morning_markets.csv")
    pd.Series(g).to_csv(OUT / "morning_gauge.csv", header=["value"])
    ch.to_csv(OUT / "morning_changes.csv", index=False)


if __name__ == "__main__":
    main()
