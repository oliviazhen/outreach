"""The signal and the three trust checks, exactly as written in rules.json. Shared by steps 5 to 9."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

CLEAN, OUT = Path("data_clean"), Path("outputs")
MODELS = ["ns", "sv", "spline", "near"]
R = json.loads(Path("rules.json").read_text())
H = R["hold_days"]


def average_gap() -> pd.DataFrame:
    g = [pd.read_csv(CLEAN / f"gap_{m}.csv", index_col="date", parse_dates=True) for m in MODELS]
    return sum(g) / len(g)                                  # blank unless all four models have a view


def same_way_share(avg: pd.DataFrame, bond: str, day: pd.Timestamp) -> float:
    """Share of the past six months the gap spent on today's side (1 = never crossed zero)."""
    s = avg[bond].loc[:day].iloc[-R["stuck_days"]:].dropna()
    return float((np.sign(s) == np.sign(s.iloc[-1])).mean()) if len(s) else np.nan


def closing_share(t: pd.DataFrame) -> pd.Series:
    """
    For each month: how much of a gap has typically been earned back over the holding period,
    from trades that had already FINISHED by then (slope of profit on gap, through zero).
    """
    done = t.dropna(subset=[f"buy_{H}"])
    xy = (done["avg"] * done[f"buy_{H}"]).groupby(done["date"]).sum()
    xx = (done["avg"] ** 2).groupby(done["date"]).sum()
    n = done.groupby("date").size()
    months = pd.DatetimeIndex(sorted(t["date"].unique()))
    wait = int(np.ceil(H / 21)) + 1                          # three months to finish, one to be safe
    cum = pd.DataFrame({"xy": xy, "xx": xx, "n": n}).reindex(months).fillna(0).cumsum().shift(wait)
    return (cum["xy"] / cum["xx"]).where(cum["n"] >= R["min_past_trades"])


def load(cost: float = R["cost_bp"]["medium"]) -> pd.DataFrame:
    """Every bond-month with its signal, its three checks and what the trade earned."""
    t = pd.read_csv(CLEAN / "trades.csv", parse_dates=["date"])
    avg = average_gap()
    t["avg"] = t[MODELS].mean(axis=1)
    t["size_bp"] = t[R["signal_model"]].abs()
    t["side"] = np.sign(t[R["signal_model"]])                # +1 buy the cheap bond, -1 sell the expensive one
    t["signal"] = t["size_bp"] >= R["signal_bp"]
    t["same_way"] = [same_way_share(avg, b, d) for b, d in zip(t["bond"], t["date"])]
    t["closing"] = t["date"].map(closing_share(t))
    t["expected"] = t["closing"] * t["side"] * t["avg"]
    t["real"] = (np.sign(t[MODELS]).mul(t["side"], axis=0) > 0).all(axis=1)
    t["worth"] = t["expected"] > cost
    t["working"] = t["same_way"] < R["stuck_share"]
    t["passed"] = t[["real", "worth", "working"]].sum(axis=1)
    t["gross"] = t["side"] * t[f"buy_{H}"]
    t["net"] = t["gross"] - cost
    d0, d1, s0, s1 = (pd.Timestamp(x) for x in R["design"] + R["test"])
    t["period"] = np.select([t["date"].between(d0, d1), t["date"].between(s0, s1)], ["design", "test"], "")
    return t


def nw_t(x: pd.Series, lags: int = 3) -> float:
    """t-statistic allowing for overlap: trades last three months but start every month (Newey-West)."""
    x = x.dropna().to_numpy()
    n, e = len(x), x - x.mean()
    v = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(v / n)) if n > lags + 2 and v > 0 else np.nan


def summary(t: pd.DataFrame, col: str = "gross") -> dict:
    """Average per trade, and a t-statistic from monthly averages (bonds move together within a month)."""
    x = t.dropna(subset=[col])
    return {"trades": len(x), "months": x["date"].nunique(), "average bp": x[col].mean(),
            "median bp": x[col].median(), "won %": 100 * (x[col] > 0).mean(),
            "t": nw_t(x.groupby("date")[col].mean())}
