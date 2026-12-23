"""Early warning: does the overnight US VIX move help forecast Kospi volatility?

Timing. Seoul is 14 hours ahead of New York in northern winter (13 in summer), so the
US session that follows a Korean close ends before the next Korean open:

    Korean close, day t (3:30 pm Seoul)
    -> US session runs (11:30 pm - 6 am Seoul); VIX closes
    -> Korean open, day t+1 (9 am Seoul)

For each Korean day t the feature `dvix` is the log change in VIX over the last US
session that closed before day t+1's Korean open. A desk sees it before Kospi opens,
but VKOSPI's close on day t does not. The forecasts are therefore made "before the
next open": VKOSPI and Kospi history up to day t's close, plus the overnight VIX move.

Two log-HAR models are compared at three horizons (next day, week, month), with the
same walk-forward, scoring and Diebold-Mariano tests as forecast.py / evaluate.py:
    har_iv       past day, week, month and VKOSPI          (the benchmark)
    har_iv_vix   the same plus the overnight VIX change
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import ANNUAL
from .evaluate import qlike
from .premium import nw_mean_test

FLOOR = 1.0
BASE = ["rv_d", "rv_w", "rv_m", "iv"]
HORIZONS = {"next day": 1, "next week": 5, "next month": 21}


def load_vix(raw_dir: Path) -> pd.Series:
    v = pd.read_csv(raw_dir / "vix_2013_2026.csv", parse_dates=["Date"])
    return v.set_index("Date")["Price"].sort_index()


def add_overnight_vix(d: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """Attach the overnight VIX move that lands between Korean day t and day t+1."""
    out = d.copy()
    dv = np.log(vix).diff().dropna().rename("dvix")              # change over each US session
    next_kr = pd.Series(out.index[1:].append(pd.DatetimeIndex([pd.NaT])), index=out.index)
    # the last US session dated before the next Korean day (it closed before that open)
    lookup = pd.DataFrame({"next_kr": next_kr}).reset_index(names="kr")
    lookup = lookup.dropna(subset=["next_kr"]).sort_values("next_kr")
    m = pd.merge_asof(lookup, dv.rename_axis("us").reset_index(), left_on="next_kr", right_on="us",
                      allow_exact_matches=False)
    # keep it only if that US session is after the Korean day itself (truly overnight)
    m.loc[m["us"] < m["kr"], "dvix"] = np.nan
    out["dvix"] = m.set_index("kr")["dvix"]
    return out


def add_target(d: pd.DataFrame, h: int) -> pd.Series:
    """Realised variance over Korean days t+1 .. t+h, annualised (vol points squared)."""
    r2 = d["ret"] ** 2
    return 1e4 * r2.rolling(h).sum().shift(-h) * ANNUAL / h


def walk_forward_h(d: pd.DataFrame, h: int, first_train: int = 756, refit_every: int = 21) -> pd.DataFrame:
    """Walk-forward forecasts of the h-day target from both models (log-HAR, as forecast.py)."""
    x = d[BASE].pow(2).assign(dvix=d["dvix"], y=add_target(d, h)).dropna()
    lx = np.log(x[BASE + ["y"]].clip(lower=FLOOR)).assign(dvix=x["dvix"])
    models = {"har_iv": BASE, "har_iv_vix": BASE + ["dvix"]}
    rows, fits = [], {}
    for i in range(first_train, len(lx)):
        if (i - first_train) % refit_every == 0:
            train = lx.iloc[: i - h + 1]                         # targets already known
            for name, cols in models.items():
                res = sm.OLS(train["y"], sm.add_constant(train[cols])).fit()
                fits[name] = (res.params, res.mse_resid)
        today = lx.iloc[i]
        # a flat next day has zero variance, which QLIKE can't score: floor it like the forecasts
        row = {"date": lx.index[i], "actual": max(x["y"].iloc[i], FLOOR)}
        for name, cols in models.items():
            p, s2 = fits[name]
            row[name] = max(np.exp(p["const"] + (p[cols] * today[cols]).sum() + s2 / 2), FLOOR)
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def horizon_table(d: pd.DataFrame) -> pd.DataFrame:
    """For each horizon: both models' QLIKE, the gain from adding VIX, and its DM test."""
    out = []
    for label, h in HORIZONS.items():
        f = walk_forward_h(d, h)
        a, b = qlike(f["actual"], f["har_iv"]), qlike(f["actual"], f["har_iv_vix"])
        dm = nw_mean_test(b - a, lags=max(h, 1))
        out.append({"horizon": label, "days": h, "forecasts": len(f),
                    "qlike_har_iv": a.mean(), "qlike_with_vix": b.mean(),
                    "gain_pct": 100 * (a.mean() - b.mean()) / a.mean(),
                    "dm_t": dm["t"], "dm_p": dm["p"]})
    return pd.DataFrame(out)


def jump_days(d: pd.DataFrame, top: float = 0.05) -> dict:
    """After the biggest overnight VIX rises, did Kospi move more than VKOSPI priced?

    Compares the next Korean day's absolute return with VKOSPI's implied one-day move
    (VKOSPI / sqrt(252) gives a one-day standard deviation; |return| averages ~0.8 of that).
    """
    x = d.dropna(subset=["dvix"]).copy()
    x["next_abs"] = x["ret"].shift(-1).abs() * 100
    x["implied_1d"] = x["iv"] / np.sqrt(ANNUAL) * np.sqrt(2 / np.pi)   # expected |move| if normal
    x = x.dropna(subset=["next_abs"])
    cut = x["dvix"].quantile(1 - top)
    big, rest = x[x["dvix"] >= cut], x[x["dvix"] < cut]
    ratio = lambda s: float((s["next_abs"] / s["implied_1d"]).mean())
    return {"cut_pct": float(100 * (np.exp(cut) - 1)), "days": int(len(big)),
            "ratio_jump": ratio(big), "ratio_other": ratio(rest),
            "next_move_jump": float(big["next_abs"].mean()), "next_move_other": float(rest["next_abs"].mean())}
