"""
Step 5: which trend speeds made and lost money, when, and in which markets.

Answers the project's main question: which speeds drove the 2024-25 trend-following
drawdown, and which drove the recovery? Compared against earlier regimes so the
recent episode can be judged against history.

Input  : outputs/pnl_daily.csv, outputs/pnl_market.csv (step 4), data_clean/markets.csv
Output : outputs/attribution_periods.csv   return, vol, Sharpe, drawdown per speed and period
         outputs/attribution_class.csv     return by asset class, speed and period
         outputs/returns_by_year.csv       net return per speed and year
         outputs/worst_drawdowns.csv       each speed's deepest drawdown, with dates

Run from the project folder:  python 5_attribution.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
OUT = Path("outputs")
ANNUAL = 252
SPEEDS = ["very fast", "fast", "medium", "slow", "very slow"]

# Key idea: named regimes, fixed in advance, so the recent episode is judged against
# history rather than picked to fit the result.
PERIODS = {
    "2008 crisis":       ("2008-10-21", "2008-12-31"),   # long, clean trends as markets fell
    "2009 reversal":     ("2009-03-01", "2009-06-30"),   # sharp rebound: classic trend-follower pain
    "2022 trends":       ("2022-01-01", "2022-12-31"),   # inflation shock: strong, lasting trends
    "2024-25 drawdown":  ("2024-05-01", "2025-05-31"),   # the episode this project is about
    "Recovery":          ("2025-06-01", "2026-12-31"),
    "Full sample":       ("2008-10-21", "2026-12-31"),
}


def load():
    d = pd.read_csv(OUT / "pnl_daily.csv", parse_dates=["date"], index_col="date")
    net = pd.DataFrame({s: d[f"{s}|net"] for s in SPEEDS})
    m = pd.read_csv(OUT / "pnl_market.csv", parse_dates=["date"])
    classes = pd.read_csv(CLEAN / "markets.csv", index_col="market")["asset_class"]
    m["asset_class"] = m["market"].map(classes)
    return net, m


def period_stats(r: pd.Series) -> dict:
    curve = (1 + r).cumprod()
    dd = curve / curve.cummax() - 1
    return {"return %": 100 * (curve.iloc[-1] - 1),
            "annualised %": 100 * (curve.iloc[-1] ** (ANNUAL / len(r)) - 1),
            "Sharpe": r.mean() / r.std() * np.sqrt(ANNUAL) if r.std() > 0 else np.nan,
            "max drawdown %": 100 * dd.min()}


def worst_drawdown(r: pd.Series) -> dict:
    curve = (1 + r).cumprod()
    dd = curve / curve.cummax() - 1
    trough = dd.idxmin()
    peak = curve.loc[:trough].idxmax()
    back = curve.loc[trough:][curve.loc[trough:] >= curve.loc[peak]]
    return {"depth %": 100 * dd.min(), "peak": peak.date(), "trough": trough.date(),
            "recovered": back.index[0].date() if len(back) else "not yet"}


def main():
    net, m = load()

    rows = []
    for name, (a, b) in PERIODS.items():
        for s in SPEEDS:
            r = net[s].loc[a:b].dropna()
            rows.append({"period": name, "speed": s, **period_stats(r)})
    periods = pd.DataFrame(rows)

    # Key idea: split each speed's result by asset class, to see WHERE the losses came from
    cls = []
    for name in ["2024-25 drawdown", "Recovery", "2022 trends"]:
        a, b = PERIODS[name]
        part = m[(m["date"] >= a) & (m["date"] <= b)]
        t = part.groupby(["speed", "asset_class"])["net"].sum().unstack() * 100
        cls.append(t.reindex(SPEEDS).assign(period=name))
    by_class = pd.concat(cls).reset_index().set_index(["period", "speed"])

    by_year = (net.groupby(net.index.year).apply(lambda g: (1 + g).prod() - 1) * 100).round(1)
    by_year.index.name = "year"
    worst = pd.DataFrame({s: worst_drawdown(net[s].dropna()) for s in SPEEDS}).T

    # Checks: class contributions add up to each speed's total over the period (to first order)
    dd = PERIODS["2024-25 drawdown"]
    total = (net.loc[dd[0]:dd[1]].sum() * 100).reindex(SPEEDS)
    parts = by_class.loc["2024-25 drawdown"].sum(axis=1).reindex(SPEEDS)
    assert np.allclose(total, parts, atol=1e-6), "asset-class split doesn't add up"

    pd.set_option("display.width", 160)
    print("Return (%) by speed and period, net of costs")
    print(periods.pivot(index="speed", columns="period", values="return %").reindex(SPEEDS)[list(PERIODS)].round(1).to_string())
    print("\nSharpe by speed and period")
    print(periods.pivot(index="speed", columns="period", values="Sharpe").reindex(SPEEDS)[list(PERIODS)].round(2).to_string())
    for name in ["2024-25 drawdown", "Recovery"]:
        print(f"\n{name}: contribution by asset class (% points, simple sum)")
        print(by_class.loc[name].drop(columns="period", errors="ignore").round(1).to_string())
    print("\nEach speed's worst drawdown")
    print(worst.to_string())
    print("\nNet return by year (%)")
    print(by_year.to_string())
    print("\nAll checks passed.")

    periods.to_csv(OUT / "attribution_periods.csv", index=False)
    by_class.to_csv(OUT / "attribution_class.csv")
    by_year.to_csv(OUT / "returns_by_year.csv")
    worst.to_csv(OUT / "worst_drawdowns.csv")


if __name__ == "__main__":
    main()
