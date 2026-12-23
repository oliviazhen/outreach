"""
Step 8: can disagreement between speeds warn of a slow-trend drawdown?

When a trend turns, fast signals flip first while slow ones still hold the old trend.
For each market and day:

    conflict = how strongly the fast signals point AGAINST the very slow position
             = max(0, -sign(very slow) x average(very fast, fast))        0 = agree, up to 2

Test 1 (predict): after a conflict, does the very slow position do worse over the next 21 days?
Test 2 (use):     cut very slow positions when conflict is high; after costs and at the same
                  10% risk, does it lose less in drawdowns and keep its long-run return?
                  Compared with a placebo that makes the same average cut at random times.

Everything uses only data known at the time: conflict at yesterday's close sets today's position.

Input  : data_clean/returns.csv, signals.csv, positions.csv, markets.csv, vol.csv (steps 1-4)
Output : outputs/warning_predict.csv, outputs/warning_overlay.csv, outputs/warning_daily.csv

Run from the project folder:  python 8_warning.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
OUT = Path("outputs")
ANNUAL = 252
HORIZON = 21              # "the next few weeks"
CUT = 0.5                 # main rule, fixed in advance: at full conflict (2), cut the position by half
SENSITIVITY = [0.25, 0.5, 0.75, 1.0]
PERIODS = {"2024-25 drawdown": ("2024-05-01", "2025-05-31"), "Recovery": ("2025-06-01", "2026-12-31"),
           "2009 reversal": ("2009-03-01", "2009-06-30")}


def _step(file):
    spec = importlib.util.spec_from_file_location(file.split(".")[0][2:], file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


returns_step = _step("4_returns.py")


def load():
    ret = pd.read_csv(CLEAN / "returns.csv", parse_dates=["date"], index_col="date")
    vol = pd.read_csv(CLEAN / "vol.csv", parse_dates=["date"], index_col="date")
    markets = pd.read_csv(CLEAN / "markets.csv", index_col="market")
    sig = pd.read_csv(CLEAN / "signals.csv", parse_dates=["date"])
    S = {s: g.pivot(index="date", columns="market", values="signal").reindex(index=ret.index, columns=ret.columns)
         for s, g in sig.groupby("speed")}
    pos = pd.read_csv(CLEAN / "positions.csv", parse_dates=["date"])
    pos = pos[pos["speed"] == "very slow"].pivot(index="date", columns="market", values="position")[ret.columns]
    return ret, vol, markets, S, pos


def conflict(S) -> pd.DataFrame:
    """Key idea: fast signals pointing against the slow position = an early sign the trend is turning."""
    fast = (S["very fast"] + S["fast"]) / 2
    return (-np.sign(S["very slow"]) * fast).clip(lower=0)


def forward_trend_return(ret, vol, S) -> pd.DataFrame:
    """Risk-adjusted return of following the very slow direction over the next 21 days."""
    daily_vol = vol / np.sqrt(ANNUAL)
    z = ret / daily_vol.shift(-1).fillna(daily_vol)                       # each day's move in units of risk
    fwd = z[::-1].rolling(HORIZON, min_periods=HORIZON).sum()[::-1].shift(-1)   # days t+1 .. t+21
    return np.sign(S["very slow"]) * fwd / np.sqrt(HORIZON)


def nw_t(x: pd.Series, lags: int = HORIZON) -> float:
    """t-stat of the mean with a Newey-West variance (the 21-day windows overlap)."""
    x = x.dropna(); u = (x - x.mean()).to_numpy(); n = len(u)
    v = (u @ u) / n + 2 * sum((1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(v / n))


def predict(c, fwd) -> pd.DataFrame:
    """Test 1: average next-21-day outcome, grouped by conflict level."""
    buckets = {"no conflict (0)": (c == 0), "mild (0-1)": (c > 0) & (c <= 1), "strong (>1)": (c > 1)}
    rows = []
    for name, mask in buckets.items():
        daily = fwd.where(mask).mean(axis=1)                               # average across markets each day
        rows.append({"conflict": name, "share of market-days %": 100 * mask.where(fwd.notna()).stack().mean(),
                     "next-21d trend return (risk units)": daily.mean(), "t (Newey-West)": nw_t(daily)})
    out = pd.DataFrame(rows).set_index("conflict")
    diff = fwd.where(c > 1).mean(axis=1) - fwd.where(c == 0).mean(axis=1)
    out.loc["strong minus none", ["next-21d trend return (risk units)", "t (Newey-West)"]] = [diff.mean(), nw_t(diff)]
    return out


def overlay(pos, scale, ret, rate) -> pd.Series:
    """Very slow with positions scaled down, re-targeted to 10% a year, after costs."""
    p = (pos * scale).fillna(0)
    simple = np.exp(ret.reindex(p.index).fillna(0)) - 1
    raw = (p * simple).sum(axis=1)
    lev = (returns_step.TARGET / np.sqrt((raw ** 2).ewm(span=60, min_periods=20).mean() * ANNUAL).shift(1)).clip(upper=3)
    p = p.mul(lev, axis=0).dropna(how="all").fillna(0)
    gross, cost = returns_step.pnl(p, ret.reindex(p.index), rate)
    return (gross.sum(axis=1) - cost.sum(axis=1)).iloc[1:]


def stats(r: pd.Series) -> dict:
    curve = (1 + r).cumprod(); dd = curve / curve.cummax() - 1
    out = {"annual return %": 100 * r.mean() * ANNUAL, "Sharpe": r.mean() / r.std() * np.sqrt(ANNUAL),
           "max drawdown %": 100 * dd.min()}
    for name, (a, b) in PERIODS.items():
        out[f"{name} %"] = 100 * ((1 + r.loc[a:b]).prod() - 1)
    return out


def main():
    ret, vol, markets, S, pos = load()
    rate = markets["asset_class"].map(returns_step.COST)
    c = conflict(S)
    fwd = forward_trend_return(ret, vol, S)

    pred = predict(c, fwd)

    # Test 2. Key idea: conflict at YESTERDAY's close scales today's position (no look-ahead)
    c_lag = c.shift(1).reindex(pos.index)
    runs = {"very slow (no rule)": overlay(pos, 1.0, ret, rate)}
    for k in SENSITIVITY:
        runs[f"cut {int(k * 100)}% at full conflict"] = overlay(pos, 1 - k * c_lag.clip(upper=2) / 2, ret, rate)
    # Placebo: the same average cut as the main rule, but at random times (fixed seed)
    main_scale = 1 - CUT * c_lag.clip(upper=2) / 2
    rng = np.random.default_rng(0)
    shuffled = pd.DataFrame(rng.permutation(main_scale.fillna(1).to_numpy().ravel()).reshape(main_scale.shape),
                            index=main_scale.index, columns=main_scale.columns)
    runs["placebo: same cut, random days"] = overlay(pos, shuffled, ret, rate)
    common = pd.concat(runs, axis=1).dropna().index
    table = pd.DataFrame({k: stats(v.loc[common]) for k, v in runs.items()}).T

    # Checks
    test = {k: v.copy() for k, v in S.items()}
    for v in test.values(): v.iloc[-30:] = -v.iloc[-30:]
    assert np.allclose(conflict(test).iloc[:-30].fillna(0), c.iloc[:-30].fillna(0)), "conflict uses future signals"

    pd.set_option("display.width", 170)
    print("Test 1: after a conflict, does following the very slow trend do worse over the next 21 days?\n")
    print(pred.round(3).to_string())
    print(f"\nTest 2: very slow with positions cut when speeds disagree (after costs, re-targeted to 10%), "
          f"{common[0].date()} to {common[-1].date()}\n")
    print(table.round(2).to_string())
    print("\nAll checks passed.")

    pred.to_csv(OUT / "warning_predict.csv")
    table.to_csv(OUT / "warning_overlay.csv")
    pd.DataFrame({k: v.loc[common] for k, v in runs.items()}).rename_axis("date").to_csv(OUT / "warning_daily.csv")


if __name__ == "__main__":
    main()
