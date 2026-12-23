"""Turn gap moves into dollars for an illustrative hedge across the two locations.

Futures settle on monthly average prices, so what matters for a hedge across locations is how
much the monthly average gap moves, not any single half-hour.
"""

import pandas as pd

from . import config


def monthly_gap_cost(hh: pd.DataFrame, position_mw: float = config.POSITION_MW) -> pd.DataFrame:
    """Monthly average gap, its change from the month before and from the trailing 12-month average,
    and the dollar effect on a position of position_mw hedged at the other location."""
    month = hh["date"].dt.to_period("M")
    m = hh.groupby(month).agg(mean_gap=("gap", "mean"), half_hours=("gap", "size"))
    m["hours"] = m["half_hours"] / 2
    m["mwh"] = position_mw * m["hours"]
    m["change_vs_prev"] = m["mean_gap"].diff()
    m["change_vs_12m_avg"] = m["mean_gap"] - m["mean_gap"].rolling(12, min_periods=6).mean().shift(1)
    m["dollars_vs_prev"] = m["change_vs_prev"] * m["mwh"]
    m["dollars_vs_12m_avg"] = m["change_vs_12m_avg"] * m["mwh"]
    m.index = m.index.astype(str)
    return m


def cost_summary(m: pd.DataFrame) -> pd.DataFrame:
    """How large and how frequent the dollar swings were."""
    d = m["dollars_vs_12m_avg"].dropna().abs()
    chg = m["change_vs_12m_avg"].dropna().abs()
    return pd.DataFrame({
        "months": [len(d)],
        "median_abs_dollars": [d.median()],
        "p90_abs_dollars": [d.quantile(0.9)],
        "max_abs_dollars": [d.max()],
        "worst_month": [d.idxmax() if len(d) else None],
        "months_gap_moved_over_20_pct": [100 * (chg > 20).mean() if len(chg) else float("nan")],
    })
