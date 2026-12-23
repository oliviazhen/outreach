"""
Step 1: measure every published signal before, between and after.

    original   the years the original study used
    waiting    from the end of those years to the year the paper was published
    published  every year after publication, to the end of 2025

Input  (data_raw/): PredictorLSretWide.parquet   monthly returns of 212 published signals, in %
                    SignalDoc.csv                who published each one, when, and on which years
Output (outputs/):  signals.csv     one row per signal: returns, t-statistics, costs and the three checks
                    decay.csv       average return by years since publication
Run from the project folder:  python 1_measure.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW, OUT = Path("data_raw"), Path("outputs")
R = json.loads(Path("rules.json").read_text())


def t_stat(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 else np.nan


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    r = pd.read_parquet(RAW / "PredictorLSretWide.parquet").set_index("date")
    r.index = pd.to_datetime(r.index)
    d = pd.read_csv(RAW / "SignalDoc.csv")
    d = d[d["Cat.Signal"] == "Predictor"].set_index("Acronym")
    assert set(r.columns) == set(d.index), "every return series needs a description"
    return r, d


def monthly_cost(period: float) -> float:
    """
    Assumed cost in % a month. At each rebalance, half of both sides is replaced: sell the old and buy the new,
    long and short, at 0.20 per 100 traded. Monthly rebalancing costs 0.40% a month, yearly about 0.03%.
    """
    return R["cost_per_100_traded"] * R["share_replaced"] * 4 / period


def main() -> None:
    r, d = load()
    year, rows, curves = r.index.year, [], {}
    for s, q in d.iterrows():
        x = r[s]
        orig = x[(year >= q["SampleStartYear"]) & (year <= q["SampleEndYear"])].dropna()
        wait = x[(year > q["SampleEndYear"]) & (year <= q["Year"])].dropna()
        post = x[year > q["Year"]].dropna()
        if min(len(orig), len(post)) < R["min_months"]:
            continue
        period = q["Portfolio Period"] if q["Portfolio Period"] > 0 else 1.0
        rows.append({"signal": s, "name": q["LongDescription"], "authors": q["Authors"], "published": int(q["Year"]), "group": q["Cat.Economic"], "rebalance_months": period,
                     "original": orig.mean(), "original_t": t_stat(orig), "waiting": wait.mean(), "waiting_months": len(wait),
                     "after": post.mean(), "after_t": t_stat(post), "after_months": len(post), "recent": x.loc["2016":].mean(), "cost": monthly_cost(period)})
        since = (post.index.year - q["Year"] - 1)
        curves[s] = post.groupby(since).mean()
    f = pd.DataFrame(rows).set_index("signal")
    f["real"] = f["original_t"] >= R["min_t"]
    f["worth"] = f["original"] - f["cost"] > R["min_net_return"]
    f["working"] = f["waiting"] >= R["keep_share"] * f["original"]
    f["passed"] = f[["real", "worth", "working"]].sum(axis=1)
    f["after_net"] = f["after"] - f["cost"]
    f["era"] = np.where(f["published"] <= R["split_year"], "early", "late")
    assert f["original"].notna().all() and f["after"].notna().all() and len(f) > 190
    OUT.mkdir(exist_ok=True)
    f.round(4).to_csv(OUT / "signals.csv")
    c = pd.DataFrame(curves).drop(columns=f.index[f["after"] > 3])            # leave out the one outlying signal, as step 2 does
    decay = pd.DataFrame({"first_year": range(1, 21, 5), "return": [c.loc[k:k + 4].mean().mean() for k in range(0, 20, 5)],
                          "share_of_original": [100 * c.loc[k:k + 4].mean().mean() / f.loc[c.loc[k:k + 4].dropna(axis=1, how="all").columns, "original"].mean() for k in range(0, 20, 5)],
                          "signals": [int(c.loc[k:k + 4].notna().any().sum()) for k in range(0, 20, 5)]})
    decay.round(3).to_csv(OUT / "decay.csv", index=False)
    print(f"{len(f)} of {len(d)} signals have at least {R['min_months']} months both before and after publication")
    print(f[["original", "waiting", "after", "recent", "cost", "after_net"]].mean().round(3).to_string(), "\n", decay.round(2).to_string(index=False))
    print("All checks passed.")


if __name__ == "__main__":
    main()
