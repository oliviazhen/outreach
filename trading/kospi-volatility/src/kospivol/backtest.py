"""Would selling Kospi volatility have made money, and does the forecast help?

Each month (every 21 trading days, no overlap) a seller sells a one-month variance swap
on KOSPI 200 at a strike equal to that day's VKOSPI, and holds it to expiry.

Profit per trade, in vol points of vega notional (the usual way variance swaps are sized):
    pnl = (K^2 - RV^2) / (2K) - cost
where K is VKOSPI and RV is realised volatility over the next 21 days. Near K this is
about K - RV, so one vol point of premium earns about one point; when RV is far above
K the loss grows with RV squared, which is the risk a seller carries.

Two strategies:
    always   sell every month
    timed    sell only when the forecast model (default har_iv, as in the Hang Seng
             study) expects realised volatility below VKOSPI; otherwise stay out

cost is charged once per trade (entry; the swap settles at expiry for free).
"""
import numpy as np
import pandas as pd

from .data import HORIZON


def trades(f: pd.DataFrame, signal: str = "har_iv", cost: float = 1.0,
           h: int = HORIZON) -> pd.DataFrame:
    """One row per monthly trade date, with both strategies' profit."""
    t = f.iloc[::h].copy()                       # every 21st forecast day: no overlapping trades
    K = np.sqrt(t["implied"])                    # strike = VKOSPI (implied column holds iv^2)
    rv = np.sqrt(t["actual"])
    fc = np.sqrt(t[signal])
    t = pd.DataFrame({"strike": K, "realised": rv, "forecast": fc}, index=t.index)
    t["pnl_always"] = (K ** 2 - rv ** 2) / (2 * K) - cost
    t["trade"] = fc < K                          # forecast says the premium is positive
    t["pnl_timed"] = np.where(t["trade"], t["pnl_always"], 0.0)
    return t


def stats(pnl: pd.Series, traded: pd.Series | None = None) -> dict:
    """Profit summary for one strategy (monthly trades, so Sharpe uses sqrt(12))."""
    active = pnl if traded is None else pnl[traded]
    cum = pnl.cumsum()
    return {
        "months": int(len(pnl)), "months_traded": int(len(active)),
        "total": float(pnl.sum()), "mean": float(pnl.mean()),
        "sharpe": float(pnl.mean() / pnl.std() * np.sqrt(12)) if pnl.std() > 0 else np.nan,
        "hit_rate": float((active > 0).mean()) if len(active) else np.nan,
        "worst_month": float(pnl.min()),
        "max_drawdown": float((cum - cum.cummax()).min()),
    }


def summary(t: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "always": stats(t["pnl_always"]),
        "timed": stats(t["pnl_timed"], t["trade"]),
    })


def skipped(t: pd.DataFrame) -> pd.DataFrame:
    """The months the timed strategy stayed out of, and what selling would have made."""
    return t.loc[~t["trade"], ["strike", "realised", "forecast", "pnl_always"]]
