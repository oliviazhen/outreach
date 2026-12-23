"""
Step 2: do three checks, all known on the day a signal is published, tell you which ones to trust afterwards?

Input  (outputs/): signals.csv
Output (outputs/): checks.csv    return after publication, with each check passed and failed
                   score.csv     return after publication, by number of checks passed
                   groups.csv    the same by type of signal
                   robust.csv    the main comparison under other choices
                   forecast.csv  predicting returns after publication from the checks (learned on early papers, tested on later ones)
Run from the project folder:  python 2_checks.py
"""

import numpy as np
import pandas as pd

OUT = "outputs/"
rng = np.random.default_rng(0)


def summary(g: pd.DataFrame) -> dict:
    return {"signals": len(g), "original": g["original"].mean(), "after": g["after"].mean(), "after net": g["after_net"].mean(),
            "kept %": 100 * g["after"].mean() / g["original"].mean(), "t above 2 %": 100 * (g["after_t"] > 2).mean(), "lost money %": 100 * (g["after"] < 0).mean()}


def gap(f: pd.DataFrame, flag: pd.Series, col: str = "after") -> tuple[float, float, float]:
    """
    Passed minus failed, with a 95% range. Whole groups of similar signals are redrawn together (2,000 times),
    because momentum signals, for example, rise and fall as one.
    """
    names = f["group"].unique()
    parts = {k: (g.loc[flag[g.index], col].to_numpy(), g.loc[~flag[g.index], col].to_numpy()) for k, g in f.groupby("group")}
    out = []
    for _ in range(2000):
        pick = rng.choice(names, len(names))
        a, b = np.concatenate([parts[k][0] for k in pick]), np.concatenate([parts[k][1] for k in pick])
        if len(a) and len(b):
            out.append(a.mean() - b.mean())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return f.loc[flag, col].mean() - f.loc[~flag, col].mean(), lo, hi


def main() -> None:
    everything = pd.read_csv(OUT + "signals.csv", index_col="signal")
    # One signal, limited to a small set of heavily shorted shares, earned over 5% a month after publication. It would lift every average
    # it belongs to, so the main results leave it out and robust.csv shows them with it.
    f = everything[everything["after"] < 3]
    assert len(everything) - len(f) == 1
    rows, score = [], []
    for era, g in (("all", f), ("early", f[f["era"] == "early"]), ("late", f[f["era"] == "late"])):
        rows.append({"era": era, "check": "all signals", "group": "all", **summary(g)})
        for c in ("real", "worth", "working"):
            d, lo, hi = gap(g, g[c])
            rows += [{"era": era, "check": c, "group": "passed", **summary(g[g[c]])}, {"era": era, "check": c, "group": "failed", **summary(g[~g[c]])},
                     {"era": era, "check": c, "group": "difference", "after": d, "low": lo, "high": hi}]
        for name, q in [(str(k), g[g["passed"] == k]) for k in range(4)] + [("0 or 1", g[g["passed"] < 2]), ("2 or 3", g[g["passed"] >= 2])]:
            score.append({"era": era, "checks passed": name, **summary(q)})
        for col, label in (("after", "3 minus the rest"), ("after_net", "3 minus the rest, after costs")):
            d, lo, hi = gap(g, g["passed"] == 3, col)
            score.append({"era": era, "checks passed": label, "after": d, "low": lo, "high": hi})
    pd.DataFrame(rows).round(3).to_csv(OUT + "checks.csv", index=False)
    pd.DataFrame(score).round(3).to_csv(OUT + "score.csv", index=False)
    pd.DataFrame([{"group": k, **summary(g)} for k, g in f.groupby("group") if len(g) >= 5]).sort_values("after").round(3).to_csv(OUT + "groups.csv", index=False)

    a, b = f[f["era"] == "early"], f[f["era"] == "late"]
    sets = {"average only": [], "original return": ["original"], "original return and checks": ["original", "real", "worth", "working"]}
    fc = []
    for name, cols in sets.items():
        X = lambda d: np.column_stack([np.ones(len(d))] + [d[c].astype(float) for c in cols])
        beta = np.linalg.lstsq(X(a), a["after"], rcond=None)[0]
        fc.append({"model": name, "typical error": (b["after"] - X(b) @ beta).abs().mean(), "squared error": ((b["after"] - X(b) @ beta) ** 2).mean()})
    pd.DataFrame(fc).round(4).to_csv(OUT + "forecast.csv", index=False)

    def three(q: pd.DataFrame, real, worth, working, col="after") -> tuple:
        k = real.astype(int) + worth.astype(int) + working.astype(int) == 3
        return int(k.sum()), q.loc[k, col].mean(), q.loc[~k, col].mean()
    n = f["original"] - f["cost"]
    cases = {"as written": (f, f["real"], f["worth"], f["working"]), "t of at least 2": (f, f["original_t"] >= 2, f["worth"], f["working"]), "t of at least 4": (f, f["original_t"] >= 4, f["worth"], f["working"]),
             "net return above 0": (f, f["real"], n > 0, f["working"]), "net return above 0.5%": (f, f["real"], n > .5, f["working"]),
             "kept a quarter": (f, f["real"], f["worth"], f["waiting"] >= .25 * f["original"]), "kept three quarters": (f, f["real"], f["worth"], f["waiting"] >= .75 * f["original"])}
    out = [dict(zip(("choice", "passing", "passed all", "the rest"), (k, *three(*v)))) for k, v in cases.items()]
    out.append(dict(zip(("choice", "passing", "passed all", "the rest"), ("last ten years only", *three(f, f["real"], f["worth"], f["working"], "recent")))))
    g = f[~f["group"].isin(["momentum"])]
    out.append(dict(zip(("choice", "passing", "passed all", "the rest"), ("without momentum", *three(g, g["real"], g["worth"], g["working"])))))
    e = everything
    out.append(dict(zip(("choice", "passing", "passed all", "the rest"), ("with the outlying signal", *three(e, e["real"], e["worth"], e["working"])))))
    k = f["passed"] == 3
    out.append({"choice": "middle signal, not average", "passing": int(k.sum()), "passed all": f.loc[k, "after"].median(), "the rest": f.loc[~k, "after"].median()})
    pd.DataFrame(out).round(3).to_csv(OUT + "robust.csv", index=False)
    for k in ("checks", "score", "groups", "forecast", "robust"):
        print(f"\n{k}\n{pd.read_csv(OUT + k + '.csv').to_string(index=False)}")
    assert f["passed"].value_counts().sum() == len(f)
    print("All checks passed.")


if __name__ == "__main__":
    main()
