"""
Step 5: do the rules written for Commonwealth bonds pick good trades among state bonds?

Output (outputs/): checks.csv   profit with each check passed and failed, and the difference within the same month
                   score.csv    profit by number of checks passed
                   states.csv   profit by state
                   years.csv    profit by year
                   path.csv     share of a gap still open after 0 to 126 trading days
                   robust.csv   the main comparison under other choices
                   delay.csv    profit if traded on the signal day or a day later (stale-price test)
Run from the project folder:  python 5_results.py
"""

import numpy as np
import pandas as pd

import trust as T

PATH = [0, 1, 2, 3, 5, 7, 10, 15, 21, 31, 42, 52, 63, 84, 105, 126]
CHECKS = {"real": "models agree", "worth": "expected gain above cost", "working": "gap has been moving"}


def within_month(x: pd.DataFrame, flag: pd.Series) -> dict:
    """Passed minus failed among trades opened in the same month, so market conditions cancel out."""
    d = x.assign(flag=flag).pivot_table(index="date", columns="flag", values="gross").dropna()
    return {"months": len(d), "average bp": (d[True] - d[False]).mean(), "t": T.nw_t(d[True] - d[False])}


def main() -> None:
    t = T.load()
    x = t[(t["period"] == "test") & t["signal"]].dropna(subset=["gross"])
    cost = T.R["cost_bp"]["medium"]

    rows = [{"check": "all signals", "group": "all", **T.summary(x)}]
    for c in CHECKS:
        rows += [{"check": c, "group": "passed", **T.summary(x[x[c]])}, {"check": c, "group": "failed", **T.summary(x[~x[c]])},
                 {"check": c, "group": "passed minus failed", **within_month(x, x[c])}]
    checks = pd.DataFrame(rows)
    checks["share %"] = 100 * checks["trades"] / len(x)
    checks.round(3).to_csv(T.OUT / "checks.csv", index=False)

    groups = [(str(k), x[x["passed"] == k]) for k in range(4)] + [("0 or 1", x[x["passed"] < 2]), ("2 or 3", x[x["passed"] >= 2])]
    score = pd.DataFrame([{"checks passed": n, **T.summary(g), "after cost": g["gross"].mean() - cost} for n, g in groups]
                         + [{"checks passed": "2 or 3 minus 0 or 1", **within_month(x, x["passed"] >= 2)}])
    score.round(3).to_csv(T.OUT / "score.csv", index=False)

    states = pd.DataFrame([{"state": s, **T.summary(g), "agree bp": g.loc[g["real"], "gross"].mean(), "disagree bp": g.loc[~g["real"], "gross"].mean(),
                            "disagree trades": int((~g["real"]).sum())} for s, g in x.groupby("state")])
    states.round(3).to_csv(T.OUT / "states.csv", index=False)
    x.groupby(x["date"].dt.year)["gross"].agg(trades="size", average_bp="mean").round(3).rename_axis("year").to_csv(T.OUT / "years.csv")

    gap = pd.read_csv(T.CLEAN / f"gap_{T.R['signal_model']}.csv", index_col="date", parse_dates=True)
    path = np.full((len(x), len(PATH)), np.nan)
    for i, (b, d, side) in enumerate(zip(x["bond"], x["date"], x["side"])):
        k = gap.index.get_loc(d)
        for j, n in enumerate(PATH):
            if k + n < len(gap):
                path[i, j] = side * gap[b].iat[k + n]
    full = np.isfinite(path).all(axis=1)
    pd.DataFrame({"days": PATH, "open %": 100 * path[full].mean(axis=0) / path[full][:, 0].mean()}).round(2).to_csv(T.OUT / "path.csv", index=False)

    delay = [{"days held": h, "start": n, "average bp": (x["side"] * x[f"{c}_{h}"]).mean()} for h in (5, 21, 63) for n, c in (("signal day", "same_day"), ("next day", "buy"))]
    pd.DataFrame(delay).round(3).to_csv(T.OUT / "delay.csv", index=False)

    base, out = dict(T.R), []
    def compare(name: str, q: pd.DataFrame) -> None:
        q = q[(q["period"] == "test") & q["signal"]].dropna(subset=["gross"])
        out.append({"choice": name, "trades": len(q), "all": q["gross"].mean(), "agree": q.loc[q["real"], "gross"].mean(), "disagree": q.loc[~q["real"], "gross"].mean(),
                    "0 or 1": q.loc[q["passed"] < 2, "gross"].mean(), "2 or 3": q.loc[q["passed"] >= 2, "gross"].mean(), "agree t": within_month(q, q["real"])["t"]})
    for name, change in {"as written": {}, "signal 1.5bp": {"signal_bp": 1.5}, "signal 3bp": {"signal_bp": 3.0}, "Nelson-Siegel signal": {"signal_model": "ns"},
                         "spline signal": {"signal_model": "spline"}, "neighbours signal": {"signal_model": "near"}}.items():
        T.R.update(base); T.R.update(change)
        compare(name, T.load())
    T.R.update(base)
    compare("without 2020-21", t[~t["date"].dt.year.isin([2020, 2021])])
    compare("NSW, VIC and QLD only", t[t["state"].isin(["NSW", "VIC", "QLD"])])
    for h in (21, 126):
        compare(f"held {h} days", t.assign(gross=t["side"] * t[f"buy_{h}"]))
    pd.DataFrame(out).round(3).to_csv(T.OUT / "robust.csv", index=False)

    for f in ("checks", "score", "states", "path", "robust", "delay"):
        print(f"\n{f}\n{pd.read_csv(T.OUT / f'{f}.csv').to_string(index=False)}")
    assert score["trades"].iloc[:4].sum() == len(x) and states["trades"].sum() == len(x)
    print("All checks passed.")


if __name__ == "__main__":
    main()
