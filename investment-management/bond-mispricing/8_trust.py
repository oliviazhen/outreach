"""
Step 8: the main test.  Do the three checks, fixed on 1992-2012, pick better trades in 2013-2026?

Output (outputs/): trust_score.csv      profit by number of checks passed
                   trust_forecast.csv   predicting profit from size alone, and from size plus the checks
                   trust_robust.csv     the same comparison with different choices
Run from the project folder:  python 8_trust.py
"""

import numpy as np
import pandas as pd

import trust as T


def by_score(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in ("design", "test"):
        x = t[(t["period"] == p) & t["signal"]].dropna(subset=["gross"])
        groups = [("all signals", x)] + [(str(k), x[x["passed"] == k]) for k in range(4)] + [("2 or 3", x[x["passed"] >= 2])]
        for name, g in groups:
            rows.append({"period": p, "checks passed": name, **T.summary(g), "after medium cost": g["net"].mean(),
                         "won after cost %": 100 * (g["net"] > 0).mean()})
        d = x.assign(high=x["passed"] >= 2).pivot_table(index="date", columns="high", values="gross").dropna()
        rows.append({"period": p, "checks passed": "2 or 3 minus 0 or 1", "months": len(d),
                     "average bp": (d[True] - d[False]).mean(), "t": T.nw_t(d[True] - d[False])})
    return pd.DataFrame(rows)


def forecast(t: pd.DataFrame) -> pd.DataFrame:
    """Learn on the design years only, then predict each later trade's profit."""
    x = t[t["signal"]].dropna(subset=["gross", "expected"])
    a, b = x[x["period"] == "design"], x[x["period"] == "test"]
    sets = {"average only": [], "size of gap": ["size_bp"],
            "size + three checks": ["size_bp", "real", "worth", "working"]}
    err, rows = {}, []
    for name, cols in sets.items():
        X = lambda d: np.column_stack([np.ones(len(d))] + [d[c].astype(float) for c in cols])
        beta = np.linalg.lstsq(X(a), a["gross"], rcond=None)[0]
        guess = X(b) @ beta
        err[name] = pd.Series((b["gross"] - guess) ** 2, index=b.index)
        rows.append({"model": name, "average squared error": err[name].mean(),
                     "rank correlation": pd.Series(guess, index=b.index).corr(b["gross"], method="spearman") if cols else np.nan})
    f = pd.DataFrame(rows)
    f["error vs size of gap %"] = 100 * (f["average squared error"] / f["average squared error"].iloc[1] - 1)
    gain = (err["size of gap"] - err["size + three checks"]).groupby(b["date"]).mean()
    gain2 = (err["average only"] - err["size + three checks"]).groupby(b["date"]).mean()
    f["t (better than size of gap)"] = [np.nan, np.nan, T.nw_t(gain)]
    f["t (better than average only)"] = [np.nan, np.nan, T.nw_t(gain2)]
    return f


def robust() -> pd.DataFrame:
    base, rows = dict(T.R), []
    cases = {"as written": {}, "signal 1.5bp": {"signal_bp": 1.5}, "signal 3bp": {"signal_bp": 3.0},
             "Nelson-Siegel signal": {"signal_model": "ns"}, "spline signal": {"signal_model": "spline"},
             "neighbours signal": {"signal_model": "near"}, "stuck at 80%": {"stuck_share": 0.8},
             "stuck at 100%": {"stuck_share": 0.999}}
    for name, change in cases.items():
        T.R.update(base); T.R.update(change)
        rows.append(_compare(name, T.load()))
    T.R.update(base)
    t = T.load()
    rows.append(_compare("without 2020-21", t[~t["date"].dt.year.isin([2020, 2021])]))
    for h in (21, 126):
        alt = t.copy(); alt["gross"] = alt["side"] * alt[f"buy_{h}"]; alt["net"] = alt["gross"] - 2
        rows.append(_compare(f"held {h} days", alt))
    return pd.DataFrame(rows)


def _compare(name: str, t: pd.DataFrame) -> dict:
    x = t[(t["period"] == "test") & t["signal"]].dropna(subset=["gross"])
    hi, lo = x[x["passed"] >= 2], x[x["passed"] < 2]
    return {"choice": name, "trades": len(x), "all signals bp": x["gross"].mean(), "t": T.summary(x)["t"],
            "0 or 1 passed bp": lo["gross"].mean(), "2 or 3 passed": len(hi), "2 or 3 passed bp": hi["gross"].mean(),
            "after medium cost bp": hi["net"].mean()}


def main() -> None:
    t = T.load()
    s, f, r = by_score(t).round(3), forecast(t).round(3), robust().round(3)
    s.to_csv(T.OUT / "trust_score.csv", index=False)
    f.to_csv(T.OUT / "trust_forecast.csv", index=False)
    r.to_csv(T.OUT / "trust_robust.csv", index=False)
    print(s.to_string(index=False), "\n\n", f.to_string(index=False), "\n\n", r.to_string(index=False))
    for p in ("design", "test"):
        q = s[s["period"] == p].set_index("checks passed")["trades"]
        assert q[["0", "1", "2", "3"]].sum() == q["all signals"], "every trade should have one score"
    print("All checks passed.")


if __name__ == "__main__":
    main()
