"""
Step 5: is it real?  Do gaps close at all, and does it matter whether the models agree?

Input:  data_clean/trades.csv and the gaps (through trust.py)
Output (outputs/): real_agreement.csv  profit when all four models agree, and when they don't
                   real_models.csv     how often each pair of models disagrees on cheap or expensive
                   real_delay.csv      profit if traded on the signal day or a day later (stale-price test)

Run from the project folder:  python 5_real.py
"""

import numpy as np
import pandas as pd

import trust as T


def main() -> None:
    t = T.load()
    s = t[t["signal"]]
    rows = []
    for p in ("design", "test"):
        x = s[s["period"] == p]
        for name, part in (("all signals", x), ("models agree", x[x["real"]]), ("models disagree", x[~x["real"]])):
            rows.append({"period": p, "group": name, "share %": 100 * len(part) / len(x), **T.summary(part)})
        # agree minus disagree, month by month (only months that have both)
        d = x.dropna(subset=["gross"]).pivot_table(index="date", columns="real", values="gross").dropna()
        rows.append({"period": p, "group": "agree minus disagree", "months": len(d),
                     "average bp": (d[True] - d[False]).mean(), "t": T.nw_t(d[True] - d[False])})
    a = pd.DataFrame(rows).round(3)
    a.to_csv(T.OUT / "real_agreement.csv", index=False)

    pairs = pd.DataFrame(index=T.MODELS, columns=T.MODELS, dtype=float)
    x = s[s["period"] == "test"]
    for m in T.MODELS:
        for n in T.MODELS:
            pairs.loc[m, n] = 100 * (np.sign(x[m]) != np.sign(x[n])).mean()
    pairs.round(1).rename_axis("model").to_csv(T.OUT / "real_models.csv")

    rows = []
    for p in ("design", "test"):
        x = s[s["period"] == p]
        for h in (5, 21, 63):
            for name, col in (("signal day", f"same_day_{h}"), ("next day", f"buy_{h}")):
                pnl = (x["side"] * x[col]).rename("pnl").to_frame().assign(date=x["date"])
                rows.append({"period": p, "days held": h, "start": name, **T.summary(pnl, "pnl")})
    d = pd.DataFrame(rows).round(3)
    d.to_csv(T.OUT / "real_delay.csv", index=False)

    print(a.to_string(index=False), "\n\nModels disagree on direction, % of test signals:\n", pairs.round(0).to_string(),
          "\n\n", d.to_string(index=False))
    assert (np.diag(pairs) == 0).all()
    print("All checks passed.")


if __name__ == "__main__":
    main()
