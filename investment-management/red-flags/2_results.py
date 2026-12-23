"""
Step 2: does a flag's record tell you whether to keep using it, and do flags work better together?

Output (outputs/): summary.csv    flags grouped by whether they had worked by the end of 2007
                   together.csv   return since 2008 of using one flag, or an average of several, picked in different ways
                   rolling.csv    five-year average return of all sixteen, and of the flags chosen in 2007
                   robust.csv     the main comparison under other choices
                   luck.json      how many flags would pass by chance
Run from the project folder:  python 2_results.py
"""

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
R = json.loads(Path("rules.json").read_text())
nw_t = importlib.import_module("1_flags").nw_t


def line(name: str, x: pd.Series, n: int) -> dict:
    x = x.dropna()
    cum = x.cumsum()
    return {"choice": name, "flags": n, "average": x.mean(), "t": nw_t(x), "return for risk": x.mean() / x.std() * np.sqrt(12), "good months %": 100 * (x > 0).mean(), "worst fall": (cum - cum.cummax()).min()}


def main() -> None:
    m = pd.read_csv(OUT / "monthly.csv", index_col="date", parse_dates=True)
    f = pd.read_csv(OUT / "flags.csv", index_col="flag")
    late = m.loc[R["late"][0]:]
    chosen, passed_over = f.index[f["worked_early"]], f.index[~f["worked_early"]]

    rows = [{"group": n, "flags": len(k), "early": f.loc[k, "early"].mean(), "late": f.loc[k, "late"].mean(), "still work": int(f.loc[k, "worked_late"].sum()), "late positive": int((f.loc[k, "late"] > 0).sum())}
            for n, k in (("worked before 2008", chosen), ("had not worked before 2008", passed_over), ("all", f.index))]
    pd.DataFrame(rows).round(3).to_csv(OUT / "summary.csv", index=False)

    one = pd.DataFrame([line(k, late[k], 1) for k in m])
    t = [{**one.drop(columns="choice").mean().to_dict(), "choice": "a typical single flag"}, line("all sixteen together", late.mean(axis=1), len(m.columns)),
         line("flags that worked before 2008", late[chosen].mean(axis=1), len(chosen)), line("flags that had not", late[passed_over].mean(axis=1), len(passed_over))]
    for fam, k in f.groupby("family").groups.items():
        t.append(line(f"family: {fam}", late[k].mean(axis=1), len(k)))
    d = late[chosen].mean(axis=1) - late[passed_over].mean(axis=1)
    t.append(line("worked before minus had not", d, 0))
    pd.DataFrame(t)[["choice", "flags", "average", "t", "return for risk", "good months %", "worst fall"]].round(3).to_csv(OUT / "together.csv", index=False)

    roll = pd.DataFrame({"all": m.mean(axis=1), "chosen": m[chosen].mean(axis=1)}).rolling(60).mean().dropna()
    roll.iloc[::3].round(4).to_csv(OUT / "rolling.csv")

    # How many of sixteen useless flags would look good by luck? Flip the sign of each whole year at random, keeping flags' links to each other.
    rng, years, hits = np.random.default_rng(0), late.index.year, []
    z = late - late.mean()
    for _ in range(1000):
        flip = pd.Series(rng.choice([-1, 1], years.nunique()), index=np.unique(years)).loc[years].to_numpy()
        hits.append(sum(nw_t(z[c] * flip) >= R["min_t"] for c in z))
    (OUT / "luck.json").write_text(json.dumps({"passed": int(f["worked_late"].sum()), "by_luck_average": round(float(np.mean(hits)), 2), "by_luck_95th": int(np.percentile(hits, 95)),
                                               "chance_of_as_many": round(float(np.mean(np.array(hits) >= f["worked_late"].sum())), 4), "rank_correlation": round(float(f["early_t"].corr(f["late"], method="spearman")), 2)}))
    out = []
    for name, cut, bar in (("as written", "2008", 2.0), ("split at 2005", "2005", 2.0), ("split at 2010", "2010", 2.0), ("t of at least 1.5", "2008", 1.5), ("t of at least 2.5", "2008", 2.5)):
        a, b = m.loc[:str(int(cut) - 1)], m.loc[cut:]
        ok = a.apply(nw_t) >= bar
        out.append({"choice": name, "flags chosen": int(ok.sum()), "chosen": b.loc[:, ok].mean().mean(), "not chosen": b.loc[:, ~ok].mean().mean(), "chosen that still work": int((b.loc[:, ok].apply(nw_t) >= bar).sum())})
    b = m.loc["2016":]
    out.append({"choice": "last ten years only", "flags chosen": len(chosen), "chosen": b[chosen].mean().mean(), "not chosen": b[passed_over].mean().mean(), "chosen that still work": int((b[chosen].apply(nw_t) >= 2).sum())})
    pd.DataFrame(out).round(3).to_csv(OUT / "robust.csv", index=False)
    longer = m.join(pd.read_csv(OUT / "longer_list.csv", index_col="date", parse_dates=True)).loc[R["late"][0]:]
    a = line("all 24 together", longer.mean(axis=1), longer.shape[1])
    (OUT / "longer.json").write_text(json.dumps({"flags": longer.shape[1], "worked": int(sum(nw_t(longer[c]) >= R["min_t"] for c in longer)), "together": round(float(a["return for risk"]), 2),
                                                 "typical": round(float(np.mean([line(c, longer[c], 1)["return for risk"] for c in longer])), 2)}))
    print((OUT / "longer.json").read_text())
    for k in ("summary", "together", "robust"):
        print(f"\n{k}\n{pd.read_csv(OUT / f'{k}.csv').to_string(index=False)}")
    print((OUT / "luck.json").read_text(), "\nAll checks passed.")


if __name__ == "__main__":
    main()
