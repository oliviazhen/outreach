"""Walk-forward forecasts of next month's realised variance.

Five models, from simplest to richest. Each predicts rv_fwd squared (annual variance,
in vol points squared) for the 21 trading days after day t, using only what is known
at the close of day t.

    naive         last month repeats itself          rv_m^2               (no fitting)
    implied       trust the options market           iv^2                 (no fitting)
    har           past day, week and month           rv_d^2, rv_w^2, rv_m^2
    har_iv        HAR plus VKOSPI                    + iv^2
    har_iv_down   HAR plus VKOSPI plus falling days  + iv^2, rv_m_down^2

No look-ahead: day j's target covers days j+1 .. j+21, so it is only fully known at the
close of day j+21. A model used on day i is therefore fitted only on rows j <= i - 21.

Fitted in logs (log-HAR, as in Corsi 2009 and most of the literature): the regression
runs on log variances, so forecasts can never go negative and one extreme day (the
5 Aug 2024 crash, the 2026 swings) can't drag the fit around. A first version fitted
in plain variance and forecast ~1 vol point on 30 Aug 2024, just after the crash.
Logs forecast the median, so each forecast is scaled up by exp(s^2 / 2), where s^2 is
the residual variance of the fit, to target the mean.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import HORIZON

FITTED = {
    "har": ["rv_d", "rv_w", "rv_m"],
    "har_iv": ["rv_d", "rv_w", "rv_m", "iv"],
    "har_iv_down": ["rv_d", "rv_w", "rv_m", "iv", "rv_m_down"],
}
MODELS = ["naive", "implied", *FITTED]
FLOOR = 1.0            # smallest allowed forecast (1 vol point squared), keeps QLIKE defined


def _variances(d: pd.DataFrame) -> pd.DataFrame:
    """Square every vol-point column, so models work in variance (what a variance swap pays)."""
    cols = ["rv_fwd", "rv_d", "rv_w", "rv_m", "rv_m_down", "iv"]
    return d[cols] ** 2


def walk_forward(d: pd.DataFrame, first_train: int = 756, refit_every: int = HORIZON,
                 h: int = HORIZON) -> pd.DataFrame:
    """Forecast each day from day `first_train` on, refitting every `refit_every` days.

    first_train = 756 days (about three years) before the first forecast.
    Returns one row per forecast day: the actual variance and each model's forecast.
    """
    v = _variances(d).dropna()
    lv = np.log(v.clip(lower=FLOOR))           # log variances; a zero-return day becomes log(1)
    rows = []
    fits = {}
    for i in range(first_train, len(v)):
        if (i - first_train) % refit_every == 0:
            train = lv.iloc[: i - h + 1]           # rows j <= i - h: targets already known
            for name, cols in FITTED.items():
                res = sm.OLS(train["rv_fwd"], sm.add_constant(train[cols])).fit()
                fits[name] = (res.params, res.mse_resid)
        today = lv.iloc[i]
        pred = {"naive": v.iloc[i]["rv_m"], "implied": v.iloc[i]["iv"]}
        for name, cols in FITTED.items():
            p, s2 = fits[name]
            pred[name] = np.exp(p["const"] + (p[cols] * today[cols]).sum() + s2 / 2)
        rows.append({"date": v.index[i], "actual": v.iloc[i]["rv_fwd"],
                     **{m: max(pred[m], FLOOR) for m in MODELS}})
    return pd.DataFrame(rows).set_index("date")


def final_coefficients(d: pd.DataFrame) -> pd.DataFrame:
    """Each fitted model's coefficients on the full sample, with Newey-West t-stats.

    For describing the models only; the forecasts above never use these.
    """
    v = np.log(_variances(d).dropna().clip(lower=FLOOR))
    out = {}
    for name, cols in FITTED.items():
        res = sm.OLS(v["rv_fwd"], sm.add_constant(v[cols])).fit(
            cov_type="HAC", cov_kwds={"maxlags": HORIZON})
        out[name] = pd.concat({"coef": res.params, "t": res.tvalues}, axis=1).stack()
    return pd.DataFrame(out)
