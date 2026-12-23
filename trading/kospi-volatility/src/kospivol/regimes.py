"""Split days into calm / normal / stressed by last month's realised volatility."""

import pandas as pd

LABELS = ["calm", "normal", "stressed"]


def label_regimes(d: pd.DataFrame) -> pd.Series:
    """Thirds of past-month realised volatility (rv_m) over the full sample.

    rv_m is known at each day's close, so no future returns are used. The cut-offs
    use the whole sample, so the regimes describe the data rather than form a
    trading rule (same choice as the Hang Seng study).
    """
    x = d["rv_m"]
    lo, hi = x.quantile([1 / 3, 2 / 3])
    reg = pd.Series(pd.NA, index=d.index, dtype="object")
    reg[x <= lo] = "calm"
    reg[(x > lo) & (x <= hi)] = "normal"
    reg[x > hi] = "stressed"
    return reg


def regime_table(d: pd.DataFrame, reg: pd.Series) -> pd.DataFrame:
    x = d.assign(regime=reg).dropna(subset=["regime"])
    g = x.groupby("regime")
    t = pd.DataFrame({
        "days": g.size(), "iv": g["iv"].mean(), "vrp": g["vrp"].mean(),
        "pct_of_iv": g["vrp_pct"].mean(),
        "share_positive": g["vrp"].apply(lambda s: (s > 0).mean()),
        "worst_vrp": g["vrp"].min(),
    })
    return t.reindex(LABELS)


"""
days: The number of trading days that fell into each market regime.
iv: The average VKOSPI in each regime, which is how much volatility options expected.
vrp: The average premium in each regime, in vol points. Positive means options overpriced volatility.
pct_of_iv: The average premium as a share of implied volatility, so calm and stressed markets can be compared fairly.
share_positive: The share of days in each regime when options were too expensive and sellers came out ahead.
worst_vrp: The single worst premium in each regime, which shows how bad a seller's worst day could get.
"""
