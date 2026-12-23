"""
Step 6: would blending the five speeds have helped?

Each blend sets its weights every 21 trading days from PAST performance only, then is
scaled back to 10% a year (blending lowers risk, so without this a blend would look
safer just by running at lower risk).

    equal weight        one-fifth each
    past Sharpe         weight by each speed's past 3-year Sharpe ratio, negatives get zero
    recent winners      weight by past 12-month return, losers get zero
    very slow alone     the best single speed over the full sample (chosen with hindsight)

(Inverse-volatility weights are not used: step 4 already scales every speed to 10%,
so they come out identical to equal weight.)

Input  : outputs/pnl_daily.csv (step 4)
Output : outputs/blend_daily.csv, outputs/blend_weights.csv, outputs/blend_summary.csv

Run from the project folder:  python 6_blend.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
ANNUAL = 252
TARGET = 0.10
REBALANCE = 21
LOOKBACK = 756          # 3 years, so every rule starts on the same day
SPEEDS = ["very fast", "fast", "medium", "slow", "very slow"]
PERIODS = {"2024-25 drawdown": ("2024-05-01", "2025-05-31"), "Recovery": ("2025-06-01", "2026-12-31")}


def load() -> pd.DataFrame:
    d = pd.read_csv(OUT / "pnl_daily.csv", parse_dates=["date"], index_col="date")
    return pd.DataFrame({s: d[f"{s}|net"] for s in SPEEDS}).dropna()


def weights(net: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Key idea: weights decided on rebalance days from data BEFORE that day, then held."""
    w = pd.DataFrame(np.nan, index=net.index, columns=SPEEDS)
    for i in range(LOOKBACK, len(net), REBALANCE):
        past = net.iloc[i - LOOKBACK:i]                      # the last 3 years, ending yesterday
        if rule == "equal weight":
            x = pd.Series(1.0, index=SPEEDS)
        elif rule == "past Sharpe":
            x = (past.mean() / past.std()).clip(lower=0)     # long memory: which speeds have earned their risk
        elif rule == "recent winners":
            # Key idea: momentum across speeds; zero weight to speeds that lost money in the last year
            x = ((1 + past.iloc[-252:]).prod() - 1).clip(lower=0)
        elif rule == "very slow alone":
            x = pd.Series([0, 0, 0, 0, 1.0], index=SPEEDS)
        if x.sum() == 0:
            x = pd.Series(1.0, index=SPEEDS)                 # everything lost: fall back to equal
        w.iloc[i] = x / x.sum()
    return w.ffill()


def blend(net: pd.DataFrame, w: pd.DataFrame) -> pd.Series:
    raw = (net * w).sum(axis=1).where(w.notna().any(axis=1))
    # Key idea: re-target 10% a year from past blend volatility, so blends are compared at equal risk
    vol = np.sqrt((raw ** 2).ewm(span=60, min_periods=20).mean() * ANNUAL).shift(1)
    return (raw * (TARGET / vol).clip(upper=3)).dropna()


def stats(r: pd.Series) -> dict:
    curve = (1 + r).cumprod()
    dd = curve / curve.cummax() - 1
    return {"annual return %": 100 * r.mean() * ANNUAL, "annual vol %": 100 * r.std() * np.sqrt(ANNUAL),
            "Sharpe": r.mean() / r.std() * np.sqrt(ANNUAL), "max drawdown %": 100 * dd.min()}


def main():
    net = load()
    rules = ["equal weight", "past Sharpe", "recent winners", "very slow alone"]
    ws = {r: weights(net, r) for r in rules}
    blends = pd.DataFrame({r: blend(net, ws[r]) for r in rules}).dropna()

    # Check: no look-ahead. Changing the last month's returns can't change earlier weights.
    test = net.copy(); test.iloc[-21:] *= -5
    for r in rules:
        assert np.allclose(weights(test, r).iloc[:-21].fillna(0), ws[r].iloc[:-21].fillna(0)), f"look-ahead in {r}"

    summary = pd.DataFrame({r: stats(blends[r]) for r in rules}).T
    for name, (a, b) in PERIODS.items():
        summary[f"{name} %"] = 100 * ((1 + blends.loc[a:b]).prod() - 1)
    avg_w = pd.DataFrame({r: ws[r].loc[blends.index].mean() for r in rules}).T * 100

    pd.set_option("display.width", 160)
    print(f"Blends from {blends.index[0].date()} to {blends.index[-1].date()}, each scaled to {TARGET:.0%} a year, after costs\n")
    print(summary.round(2).to_string())
    print("\nAverage weight on each speed (%)")
    print(avg_w.round(0).to_string())
    print("\nAll checks passed.")

    blends.rename_axis("date").to_csv(OUT / "blend_daily.csv")
    pd.concat({r: ws[r] for r in rules}, names=["rule", "date"]).dropna().to_csv(OUT / "blend_weights.csv")
    summary.to_csv(OUT / "blend_summary.csv")


if __name__ == "__main__":
    main()
