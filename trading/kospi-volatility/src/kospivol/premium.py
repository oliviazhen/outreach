"""The volatility risk premium: implied minus subsequently realised volatility."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import HORIZON


def nw_mean_test(x: pd.Series, lags: int = HORIZON) -> dict:
    """Mean of x with a Newey-West t-stat (windows overlap, so plain t-stats overstate)."""
    x = x.dropna()
    res = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"mean": float(res.params[0]), "t": float(res.tvalues[0]),
            "p": float(res.pvalues[0]), "n": int(len(x))}


def premium_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["rv_fwd"]).copy()
    d["vrp"] = d["iv"] - d["rv_fwd"]                    # vol points
    d["vrp_var"] = (d["iv"] ** 2 - d["rv_fwd"] ** 2) / 100   # variance points / 100
    d["vrp_pct"] = d["vrp"] / d["iv"]                    # share of implied vol
    return d


def summarise(d: pd.DataFrame) -> dict:
    vol = nw_mean_test(d["vrp"])
    var = nw_mean_test(d["vrp_var"])
    worst = d["vrp"].idxmin()
    return {
        "start": str(d.index.min().date()), "end": str(d.index.max().date()),
        "days": vol["n"],
        "mean_iv": float(d["iv"].mean()), "mean_rv": float(d["rv_fwd"].mean()),
        "vrp_mean": vol["mean"], "vrp_t": vol["t"],
        "var_t": var["t"], "var_p": var["p"],
        "share_positive": float((d["vrp"] > 0).mean()),
        "pct_of_iv": float(d["vrp_pct"].mean()),
        "worst_day": str(worst.date()), "worst_vrp": float(d.loc[worst, "vrp"]),
    }


def by_year(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(d.index.year)
    return pd.DataFrame({
        "iv": g["iv"].mean(), "rv_fwd": g["rv_fwd"].mean(), "vrp": g["vrp"].mean(),
        "share_positive": g["vrp"].apply(lambda s: (s > 0).mean()),
        "pct_of_iv": g["vrp_pct"].mean(), "days": g.size(),
    })
