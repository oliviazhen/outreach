"""Find stressed days and group them into dated episodes."""

import pandas as pd

from . import config


def stress_days(daily: pd.DataFrame, level: float = config.STRESS_DAILY_AVG) -> pd.Series:
    """A day is stressed when the daily average price at either node passes the level."""
    return daily["max_avg"] > level


def episodes(daily: pd.DataFrame, stressed: pd.Series, merge_days: int = config.STRESS_MERGE_DAYS) -> pd.DataFrame:
    """Group stressed days into episodes. Days within merge_days of each other join one episode."""
    days = daily.index[stressed]
    cols = ["episode", "start", "end", "days_stressed", "peak_date", "peak_daily_avg",
            "mean_gap", "max_abs_gap"]
    if len(days) == 0:
        return pd.DataFrame(columns=cols)
    groups, current = [], [days[0]]
    for d in days[1:]:
        if (d - current[-1]).days <= merge_days:
            current.append(d)
        else:
            groups.append(current)
            current = [d]
    groups.append(current)

    rows = []
    for i, g in enumerate(groups, start=1):
        window = daily.loc[g[0]:g[-1]]
        rows.append({
            "episode": i,
            "start": g[0].date(),
            "end": g[-1].date(),
            "days_stressed": len(g),
            "peak_date": window["max_avg"].idxmax().date(),
            "peak_daily_avg": window["max_avg"].max(),
            "mean_gap": window["gap_mean"].mean(),
            "max_abs_gap": window["gap_abs_max"].max(),
        })
    return pd.DataFrame(rows, columns=cols)
