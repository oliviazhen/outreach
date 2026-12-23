"""
Step 6: is it worth trading?  How much cost can the signal survive?

A round trip buys and sells the bond (one full bid-ask spread) and the two hedge bonds, which
together carry the same risk (another full spread). So cost = 2 x the bid-ask spread:
    low 1bp (0.5bp spread), medium 2bp (1bp spread), high 4bp (2bp spread).

Output (outputs/): costs_periods.csv  profit before and after each cost level
                   costs_size.csv     profit by size of the gap
                   costs_check.csv    profit of trades expected to beat the cost, and the rest
Run from the project folder:  python 6_costs.py
"""

import pandas as pd

import trust as T


def main() -> None:
    t = T.load()
    s = t[t["signal"]].dropna(subset=["gross"])
    rows, sizes, checks = [], [], []
    for p in ("design", "test"):
        x = s[s["period"] == p]
        r = {"period": p, **T.summary(x), "break-even spread bp": x["gross"].mean() / 2}
        for level, c in T.R["cost_bp"].items():
            r[f"after {level} cost"] = x["gross"].mean() - c
            r[f"won after {level} %"] = 100 * (x["gross"] > c).mean()
        rows.append(r)
        for name, k in (("worth trading", x[x["worth"]]), ("not worth trading", x[~x["worth"]])):
            checks.append({"period": p, "group": name, "share %": 100 * len(k) / len(x), **T.summary(k)})
        for lo, hi in ((2, 3), (3, 4), (4, 6), (6, 99)):
            k = x[(x["size_bp"] >= lo) & (x["size_bp"] < hi)]
            sizes.append({"period": p, "from bp": lo, "to bp": hi, **T.summary(k)})
    c, z = pd.DataFrame(rows).round(3), pd.DataFrame(sizes).round(3)
    c.to_csv(T.OUT / "costs_periods.csv", index=False)
    pd.DataFrame(checks).round(3).to_csv(T.OUT / "costs_check.csv", index=False)
    z.to_csv(T.OUT / "costs_size.csv", index=False)
    print(c.T.to_string(), "\n\n", z.to_string(index=False))
    assert abs(c["average bp"] / 2 - c["break-even spread bp"]).max() < 0.002
    print("All checks passed.")


if __name__ == "__main__":
    main()
