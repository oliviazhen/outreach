"""Score the forecasts and test whether one model really beats another.

Two loss measures, lower is better:
    QLIKE   y/f - log(y/f) - 1   the main score: judges forecasts by ratio, so calm and
                                  stressed months count fairly, and under-forecasting
                                  volatility costs more than over-forecasting
    MSE     (y - f)^2            for reference: dominated by the few biggest months

Diebold-Mariano (DM) test: is model A's average loss lower than model B's by more than
chance? It is the mean of the daily loss difference with a Newey-West t-stat (forecast
windows overlap, as in premium.py). A negative t means A beats B.
Benchmark: HAR (as in the Hang Seng study). VKOSPI itself is also used as a benchmark,
because it turns out to be the best model.
"""
import numpy as np
import pandas as pd

from .forecast import MODELS
from .premium import nw_mean_test


def qlike(actual: pd.Series, fc: pd.Series) -> pd.Series:
    r = actual / fc
    return r - np.log(r) - 1


def mse(actual: pd.Series, fc: pd.Series) -> pd.Series:
    return (actual - fc) ** 2


def losses(f: pd.DataFrame, loss=qlike) -> pd.DataFrame:
    """One column of daily losses per model."""
    return pd.DataFrame({m: loss(f["actual"], f[m]) for m in MODELS})


def scorecard(f: pd.DataFrame, groups: pd.Series | None = None) -> pd.DataFrame:
    """Average QLIKE per model, overall or within each group (regime, period)."""
    L = losses(f)
    if groups is None:
        return L.mean().to_frame("all").T
    return L.groupby(groups.reindex(L.index)).mean()


def dm_test(f: pd.DataFrame, a: str, b: str, loss=qlike) -> dict:
    """Diebold-Mariano: mean of loss(a) - loss(b), with a Newey-West t-stat."""
    diff = loss(f["actual"], f[a]) - loss(f["actual"], f[b])
    r = nw_mean_test(diff)
    return {"model": a, "vs": b, "mean_diff": r["mean"], "t": r["t"], "p": r["p"]}


def dm_table(f: pd.DataFrame, benchmark: str, mask: pd.Series | None = None) -> pd.DataFrame:
    """Every other model against one benchmark, optionally on a subset of days."""
    g = f if mask is None else f[mask.reindex(f.index).fillna(False).astype(bool)]
    return pd.DataFrame([dm_test(g, m, benchmark) for m in MODELS if m != benchmark])
