"""Stage 2: test and remove the trading-day (calendar) effect.

Each business is classed as growing or shrinking on its month-on-month revenue
change. If a month has more weekdays than the last, more businesses cross the
+/-2% line for calendar reasons alone. The Index is a 3-month average, so the
regressors are the 3-month average of the monthly % change in:
  - calendar days in the month
  - weekdays in the month (optionally minus public holidays)
Shift's calendar-month factors remove the average pattern for each month, but
not the weekday mix, which changes from year to year.
"""
import numpy as np
import pandas as pd
import holidays
import statsmodels.api as sm
from scipy import stats

from . import config as C

# Three ways to count trading days. I let the out-of-sample test pick one.
VARIANTS = {
    "weekdays": "Mon-Fri count, no holidays",
    "weekdays_easter": "Mon-Fri minus Good Friday and Easter Monday",
    "weekdays_holidays": "Mon-Fri minus all public holidays",
}


def _holiday_dates(variant: str, years, state: str | None = None) -> list:
    # States have their own holidays, so state series use their own calendar.
    if variant == "weekdays":
        return []
    cal = holidays.Australia(subdiv=state.upper() if state else None, years=years)
    if variant == "weekdays_easter":
        # Easter moves between March and April, so Shift's month factors can't absorb it.
        return [d for d, name in cal.items() if "Good Friday" in name or "Easter Monday" in name]
    return list(cal.keys())


def calendar_regressors(index: pd.DatetimeIndex, variant: str = "weekdays",
                        state: str | None = None) -> pd.DataFrame:
    """Calendar regressors aligned to the Index's month-end dates."""
    # Start a few months early so the first rolling average isn't empty.
    months = pd.date_range(index.min() - pd.offsets.MonthEnd(C.ROLL + 1), index.max(), freq="ME")
    hol = _holiday_dates(variant, range(months.min().year, months.max().year + 1), state)
    cal = pd.DataFrame(index=months)
    cal["days"] = months.day
    cal["weekdays"] = [np.busday_count(d.replace(day=1).date(),
                                       (d + pd.Timedelta(days=1)).date(), holidays=hol)
                       for d in months]
    # % change on last month, then a 3-month average to match how the Index is built.
    out = pd.DataFrame(index=months)
    out["cal_days"] = (cal.days.pct_change() * 100).rolling(C.ROLL).mean()
    out["cal_weekdays"] = (cal.weekdays.pct_change() * 100).rolling(C.ROLL).mean()
    return out.reindex(index)


def fit_calendar(y: pd.Series, X: pd.DataFrame):
    # HAC standard errors because neighbouring months share 2 of their 3 months.
    d = pd.concat([y.rename("y"), X], axis=1, sort=False).dropna()
    return sm.OLS(d.y, sm.add_constant(d[X.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})


def dm_test(e_base: np.ndarray, e_model: np.ndarray, lag: int = 2) -> tuple[float, float]:
    """Diebold-Mariano test on squared errors. Positive t = model beats base."""
    # Loss gap each month, with a Newey-West variance for autocorrelation.
    d = e_base ** 2 - e_model ** 2
    n = len(d)
    dc = d - d.mean()
    lrv = dc @ dc / n + 2 * sum((1 - k / (lag + 1)) * (dc[k:] @ dc[:-k] / n) for k in range(1, lag + 1))
    t = d.mean() / np.sqrt(lrv / n)
    return float(t), float(2 * (1 - stats.norm.cdf(abs(t))))


def out_of_sample(y: pd.Series, X: pd.DataFrame, start: str = C.OOS_START) -> dict:
    """Expanding-window forecasts: calendar model vs a constant (mean) model."""
    # Each month is forecast using only earlier months, so no look-ahead.
    # TODO: the mean is an easy baseline. Try last month's value or AR(1) next.
    e_base, e_cal = [], []
    for t in y.loc[start:].index:
        train = y.loc[:t - pd.offsets.MonthEnd(1)]
        res = fit_calendar(train, X.loc[train.index])
        pred = res.params["const"] + X.loc[t] @ res.params[X.columns]
        e_cal.append(y[t] - pred)
        e_base.append(y[t] - train.mean())
    e_base, e_cal = np.array(e_base), np.array(e_cal)
    t_dm, p_dm = dm_test(e_base, e_cal)
    return {"oos_r2": round(1 - (e_cal ** 2).sum() / (e_base ** 2).sum(), 3),
            "dm_t": round(t_dm, 2), "dm_p": round(p_dm, 4), "n_oos": len(e_cal)}


def adjust(y: pd.Series, X: pd.DataFrame, res) -> pd.Series:
    """Remove the calendar component, keeping the series' average level."""
    # Centre the effect so adjusting only removes the swings, not the level.
    effect = X @ res.params[X.columns]
    return y - (effect - effect.mean())


def run(panel: pd.DataFrame) -> dict:
    # 1. Choose the calendar definition on the national Index, out of sample.
    # Note: picking the best of three on the same test flatters its score a bit.
    y = panel["national"]
    tests = {}
    for v in VARIANTS:
        X = calendar_regressors(panel.index, v)
        res = fit_calendar(y, X)
        tests[v] = {"in_sample_r2": round(res.rsquared, 3),
                    "t_weekdays": round(res.tvalues["cal_weekdays"], 2),
                    "t_days": round(res.tvalues["cal_days"], 2),
                    **out_of_sample(y, X)}
    best = max(tests, key=lambda v: tests[v]["oos_r2"])

    # 2. Robustness on the chosen definition: post-COVID only.
    # Checks the effect isn't just the 2021-22 reopening swings.
    X_nat = calendar_regressors(panel.index, best)
    post = fit_calendar(y.loc[C.POST_COVID_START:], X_nat.loc[C.POST_COVID_START:])

    # 3. Estimate and remove the effect series by series.
    # Uses the full sample, so the adjusted series has some look-ahead.
    adjusted, effects = pd.DataFrame(index=panel.index), []
    for col in panel.columns:
        state = col if col in C.SEGMENTS["state"] else None
        X = calendar_regressors(panel.index, best, state)
        res = fit_calendar(panel[col], X)
        adjusted[col] = adjust(panel[col], X, res)
        effects.append({"series": col, "r2": round(res.rsquared, 3),
                        "b_weekdays": round(res.params["cal_weekdays"], 3),
                        "t_weekdays": round(res.tvalues["cal_weekdays"], 2),
                        "b_days": round(res.params["cal_days"], 3),
                        "t_days": round(res.tvalues["cal_days"], 2),
                        "sd_raw_change": round(panel[col].diff().std(), 2),
                        "sd_adj_change": round(adjusted[col].diff().std(), 2)})

    adjusted.to_csv(C.PROCESSED / "index_calendar_adjusted.csv")
    pd.DataFrame(effects).to_csv(C.OUT / "calendar_effects_by_series.csv", index=False)
    pd.DataFrame(tests).T.to_csv(C.OUT / "calendar_variant_tests.csv")
    X_nat.to_csv(C.PROCESSED / "calendar_regressors_national.csv")
    return {"variant_tests": tests, "chosen": best,
            "post_covid": {"r2": round(post.rsquared, 3),
                           "t_weekdays": round(post.tvalues["cal_weekdays"], 2)},
            "national": next(e for e in effects if e["series"] == "national")}