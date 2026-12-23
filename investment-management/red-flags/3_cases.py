"""
Step 3: the four examples on the page. Chosen as illustrations, after seeing the results. Every flag is shown further down the page.

Output (outputs/): cases.json   each flag's record to the end of 2007, and what it did afterwards
Run from the project folder:  python 3_cases.py
"""

import json

import pandas as pd

CASES = ["noa_at", "taccruals_at", "dsale_dinv", "at_gr1"]


def main() -> None:
    m = pd.read_csv("outputs/monthly.csv", index_col="date", parse_dates=True)
    f = pd.read_csv("outputs/flags.csv", index_col="flag")
    total = lambda x: [0.0] + [round(float(v), 1) for v in x.cumsum().iloc[2::3]]             # every third month
    out = [{"flag": k, **{c: (v.item() if hasattr(v, "item") else v) for c, v in f.loc[k].items()}, "before": total(m[k].loc[:"2007"].dropna()), "after": total(m[k].loc["2008":])} for k in CASES]
    for c in out:
        assert abs(c["after"][-1] / 216 - c["late"]) < 0.01
        print(c["name"], "early", c["early"], "t", c["early_t"], "| late", c["late"], "t", c["late_t"], "total", c["after"][-1])
    json.dump(out, open("outputs/cases.json", "w"), indent=1)
    json.dump({k: total(m[k].loc["2008":]) for k in m}, open("outputs/paths.json", "w"))
    print("All checks passed.")


if __name__ == "__main__":
    main()
