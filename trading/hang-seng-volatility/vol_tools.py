"""
Tools for working with volatility data, including realised vol, Newey-West regression and forecast evaluation.
Mathematical Formulae are in the docstrings of each function. See the README for a high-level overview.
"""

import numpy as np
import pandas as pd
from scipy import stats

WINDOW = 21                 # trading days in roughly one month
DAYS_PER_YEAR = 252

# Chart colours (blue, orange, aqua, yellow, magenta), always used in this order
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GREY = "#9c9c9c"


# ---------- Realised volatility ----------

def realised_vol(ret: pd.Series, window: int = WINDOW) -> pd.DataFrame:
    """Annualised realised vol in vol points from daily log returns.
    rv_past uses the window ending today. rv_fwd uses the window starting tomorrow."""
    sq_sum = (ret**2).rolling(window).sum()
    scale = DAYS_PER_YEAR / window
    return pd.DataFrame({"rv_past": 100 * np.sqrt(sq_sum * scale),
                         "rv_fwd": 100 * np.sqrt(sq_sum.shift(-window) * scale)}, index=ret.index)


# ---------- Newey-West (HAC) regression ----------

def hac_ols(y, X, lags: int = WINDOW) -> dict:
    """OLS with Newey-West standard errors (Bartlett weights).
    Needed because 21-day windows overlap, so neighbouring days share most of their data
    and ordinary standard errors would overstate how sure we are."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    u = X * resid[:, None]
    S = u.T @ u
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1 - lag / (lags + 1)
        G = u[lag:].T @ u[:-lag]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(cov))
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else np.nan
    return {"params": beta, "se": se, "t": beta / se, "cov": cov, "n": n, "r2": r2}


def nw_mean(x, lags: int = WINDOW) -> tuple[float, float, float]:
    """Mean of a series with a Newey-West t-stat and two-sided p-value."""
    x = pd.Series(x).dropna().to_numpy(float)
    fit = hac_ols(x, np.ones(len(x)), lags)
    t = fit["t"][0]
    return fit["params"][0], t, 2 * stats.norm.sf(abs(t))


# ---------- Forecast evaluation ----------

def qlike(actual, forecast):
    """QLIKE loss on variances. Zero for a perfect forecast and robust to noisy proxies
    (Patton 2011). Penalises under-predicting variance more than over-predicting."""
    ratio = np.asarray(actual, float) / np.asarray(forecast, float)
    return ratio - np.log(ratio) - 1


def mse(actual, forecast):
    return (np.asarray(actual, float) - np.asarray(forecast, float)) ** 2


def diebold_mariano(loss_model, loss_base, lags: int = WINDOW) -> tuple[float, float, float]:
    """Diebold-Mariano test. Negative mean difference means the model beats the base."""
    d = np.asarray(loss_model, float) - np.asarray(loss_base, float)
    return nw_mean(d[~np.isnan(d)], lags)


def mincer_zarnowitz(actual, forecast, lags: int = WINDOW) -> dict:
    """Regress actual on forecast. A good forecast has intercept 0 and slope 1.
    Returns the coefficients, R squared and the p-value of the joint test."""
    a = np.asarray(actual, float)
    f = np.asarray(forecast, float)
    keep = ~(np.isnan(a) | np.isnan(f))
    fit = hac_ols(a[keep], np.column_stack([np.ones(keep.sum()), f[keep]]), lags)
    diff = fit["params"] - np.array([0.0, 1.0])
    wald = float(diff @ np.linalg.solve(fit["cov"], diff))
    return {"alpha": fit["params"][0], "beta": fit["params"][1], "r2": fit["r2"],
            "p_unbiased": stats.chi2.sf(wald, 2)}


# ---------- Charts ----------

def style_axes(ax) -> None:
    """Quiet axes so the data stands out."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors="#555555", labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
