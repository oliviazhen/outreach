"""
Step 3: the four examples on the page. Chosen as illustrations, after seeing the results.

Output (outputs/): cases.json   each signal's record on the day it was published, and what $1 of exposure earned afterwards
Run from the project folder:  python 3_cases.py
"""

import importlib
import json

import pandas as pd

CASES = ["BMdec", "NOA", "Illiquidity", "GP"]


def main() -> None:
    r, _ = importlib.import_module("1_measure").load()
    f = pd.read_csv("outputs/signals.csv", index_col="signal")
    out = []
    for s in CASES:
        q = f.loc[s]
        post = r.loc[r.index.year > q["published"], s].dropna()
        path = [0.0] + [round(float(v), 1) for v in post.cumsum()]
        assert abs(path[-1] / len(post) - q["after"]) < 0.01
        out.append({"signal": s, **{k: (v.item() if hasattr(v, "item") else v) for k, v in q.items()}, "path": path[::3] + ([path[-1]] if (len(path) - 1) % 3 else []), "last_year": int(post.index[-1].year)})
    open("outputs/cases.json", "w").write(json.dumps(out, indent=1))
    for c in out:
        print(c["name"], c["published"], "t", round(c["original_t"], 1), "checks", c["real"], c["worth"], c["working"], "after", round(c["after"], 2), "total", c["path"][-1])
    print("All checks passed.")


if __name__ == "__main__":
    main()
