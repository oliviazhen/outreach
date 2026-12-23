"""Describe the Otahuhu-Benmore price gap: how often, which way, when, and for how long."""

import pandas as pd

from . import config


def frequency_table(hh: pd.DataFrame, thresholds=config.GAP_THRESHOLDS) -> pd.DataFrame:
    """Share of half-hours where the gap passed each threshold, before and after real-time pricing."""
    rows = []
    for label, part in [("all", hh), ("before RTP", hh[~hh["rtp"]]), ("after RTP", hh[hh["rtp"]])]:
        if part.empty:
            continue
        row = {"period": label, "half_hours": len(part)}
        for t in thresholds:
            row[f"abs_gap_over_{t}_pct"] = 100 * (part["gap"].abs() > t).mean()
            row[f"ota_dearer_by_{t}_pct"] = 100 * (part["gap"] > t).mean()
            row[f"ben_dearer_by_{t}_pct"] = 100 * (part["gap"] < -t).mean()
        row["mean_gap"] = part["gap"].mean()
        row["median_abs_gap"] = part["gap"].abs().median()
        rows.append(row)
    return pd.DataFrame(rows)


def heatmap_table(hh: pd.DataFrame, stat: str = "mean") -> pd.DataFrame:
    """Gap by hour of day (rows) and calendar month (columns)."""
    if stat == "share20":
        values = (hh["gap"].abs() > 20).astype(float) * 100
        return hh.assign(v=values).pivot_table(index="hour", columns="month", values="v", aggfunc="mean")
    return hh.pivot_table(index="hour", columns="month", values="gap", aggfunc=stat)


def monthly_share(hh: pd.DataFrame, threshold: float = 20) -> pd.Series:
    """Share of half-hours each calendar month where |gap| exceeded the threshold."""
    flag = (hh["gap"].abs() > threshold).astype(float) * 100
    return flag.groupby(hh["date"].dt.to_period("M")).mean()


def gap_events(hh: pd.DataFrame, threshold: float = config.EVENT_THRESHOLD) -> pd.DataFrame:
    """Runs of consecutive half-hours where |gap| stayed above the threshold.

    Each event has a start, end, length in half-hours, peak gap, mean gap and direction.
    """
    hh = hh.sort_values(["date", "period"]).reset_index(drop=True)
    above = hh["gap"].abs() > threshold
    run_id = (above != above.shift()).cumsum()
    events = []
    for _, block in hh[above].groupby(run_id[above]):
        peak_idx = block["gap"].abs().idxmax()
        events.append({
            "start_date": block["date"].iloc[0].date(),
            "start_period": int(block["period"].iloc[0]),
            "end_date": block["date"].iloc[-1].date(),
            "end_period": int(block["period"].iloc[-1]),
            "half_hours": len(block),
            "peak_gap": hh.loc[peak_idx, "gap"],
            "mean_gap": block["gap"].mean(),
            "ota_at_peak": hh.loc[peak_idx, "ota"],
            "ben_at_peak": hh.loc[peak_idx, "ben"],
            "direction": "Otahuhu dearer" if block["gap"].mean() > 0 else "Benmore dearer",
        })
    cols = ["start_date", "start_period", "end_date", "end_period", "half_hours",
            "peak_gap", "mean_gap", "ota_at_peak", "ben_at_peak", "direction"]
    return pd.DataFrame(events, columns=cols)


def top_events(events: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The n largest events by peak absolute gap. Add a 'cause' column by hand after checking reports."""
    out = events.assign(abs_peak=events["peak_gap"].abs()).nlargest(n, "abs_peak").drop(columns="abs_peak")
    out["cause"] = ""
    return out.reset_index(drop=True)


def duration_summary(events: pd.DataFrame) -> pd.DataFrame:
    """How long gap events last, in hours."""
    hours = events["half_hours"] / 2
    return pd.DataFrame({
        "events": [len(events)],
        "median_hours": [hours.median()],
        "p90_hours": [hours.quantile(0.9)],
        "max_hours": [hours.max()],
    })


def gap_under_stress(hh: pd.DataFrame, price_level: float = 200) -> pd.DataFrame:
    """Compare the gap when Otahuhu is above versus below a price level."""
    high = hh["ota"] > price_level
    rows = []
    for label, part in [(f"Otahuhu <= {price_level}", hh[~high]), (f"Otahuhu > {price_level}", hh[high])]:
        rows.append({
            "condition": label,
            "half_hours": len(part),
            "mean_abs_gap": part["gap"].abs().mean() if len(part) else float("nan"),
            "share_abs_gap_over_20_pct": 100 * (part["gap"].abs() > 20).mean() if len(part) else float("nan"),
        })
    return pd.DataFrame(rows)
