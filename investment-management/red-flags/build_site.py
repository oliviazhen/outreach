"""
Build the paper and the interactive page from the pipeline's outputs. Every number in both comes from outputs/.

Run after the pipeline:  python build_site.py      (needs LaTeX with the acmart class, and pandoc)
"""

import json
from pathlib import Path

import pandas as pd

import site_tools as S

OUT = Path("outputs")
f = pd.read_csv(OUT / "flags.csv", index_col="flag")
m = pd.read_csv(OUT / "monthly.csv", index_col="date", parse_dates=True)
summ = pd.read_csv(OUT / "summary.csv", index_col="group")
tog = pd.read_csv(OUT / "together.csv", index_col="choice")
rob = pd.read_csv(OUT / "robust.csv", index_col="choice")
luck = json.loads((OUT / "luck.json").read_text())
more = json.loads((OUT / "longer.json").read_text())
ONE, ALL, PAST, NOT = "a typical single flag", "all sixteen together", "flags that worked before 2008", "flags that had not"
ROB = {"as written": "Main specification", "split at 2005": "Divided at 2005", "split at 2010": "Divided at 2010", "t of at least 1.5": "$t$ of at least 1.5", "t of at least 2.5": "$t$ of at least 2.5", "last ten years only": "Returns since 2016 only"}
WORDS = {3: "three", 5: "five", 8: "eight"}


def numbers() -> dict:
    f2, f1 = lambda v: f"{v:.2f}" if v >= 0 else f"$-${abs(v):.2f}", lambda v: f"{v:.1f}" if v >= 0 else f"$-${abs(v):.1f}"
    i0 = lambda v: str(int(round(abs(v))))
    n = {"pl": WORDS[int(f["worked_late"].sum())], "luck": f1(luck["by_luck_average"]), "luck95": {2: "two"}[luck["by_luck_95th"]], "posl": {15: "fifteen"}[int((f["late"] > 0).sum())], "avg": f2(tog.loc[ALL, "average"]), "wall": i0(tog.loc[ALL, "worst fall"]),
         "wone": i0(tog.loc[ONE, "worst fall"]), "rank": f2(luck["rank_correlation"]), "ch": f2(tog.loc[PAST, "average"]), "nch": f2(tog.loc[NOT, "average"]), "chd": f1(tog.loc["worked before minus had not", "t"]),
         "sall": f2(tog.loc[ALL, "return for risk"]), "sone": f2(tog.loc[ONE, "return for risk"]), "sch": f2(tog.loc[PAST, "return for risk"])}
    n |= {"Ln": more["flags"], "Lw": more["worked"], "Lt": f2(more["together"]), "Lo": f2(more["typical"])}
    rows = []
    for fam, g in f.groupby("family", sort=False):
        rows += [("\\addlinespace\n" if rows and i == 0 else "") + f"{r['name']} & {f2(r['early'])} ({f1(r['early_t'])}) & {f2(r['late'])} ({f1(r['late_t'])}) \\\\" for i, (_, r) in enumerate(g.iterrows())]
    n["flags"] = "\n".join(rows) + "\n"
    n["robust"] = "\n".join(f"{ROB[c]} & {int(r['flags chosen'])} & {f2(r['chosen'])} & {f2(r['not chosen'])} \\\\" for c, r in rob.iterrows()) + "\n"
    # sentences in the paper that would be wrong if the results changed
    was, now = f["worked_early"], f["worked_late"]
    assert set(f.index[was]) == {"chcsho_12m", "dbnetis_at", "noa_at"} and now[was].all() and now[~was].sum() == 5 and list(f["late"].nlargest(2).index) == ["inv_gr1", "dsale_dinv"] or list(f["late_t"].nlargest(2).index) == ["dsale_dinv", "inv_gr1"]
    fam = tog[tog.index.str.startswith("family")]["return for risk"]
    vol = lambda k: tog.loc[k, "average"] / tog.loc[k, "return for risk"]
    assert fam.max() < tog.loc[ALL, "return for risk"] and abs(tog.loc[ALL, "average"] - tog.loc[ONE, "average"]) < 0.005 and abs(tog.loc["worked before minus had not", "t"]) < 1.96
    single = (m.loc["2008":].std()).mean()
    assert m.loc["2008":].mean(axis=1).std() < single / 2 and rob.loc["split at 2010", "chosen"] <= rob.loc["split at 2010", "not chosen"]
    return n


def fig_a(ax) -> None:
    for q, c in ((f[~f["worked_early"]], S.PALE), (f[f["worked_early"]], S.DARK)):
        ax.scatter(q["early"], q["late"], s=16, color=c, linewidths=0, zorder=3)
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.5)
    ax.set(xlim=(-0.65, 0.55), ylim=(-0.3, 0.6), xlabel="Return 1991–2007", ylabel="Return 2008–2025")


def fig_b(ax) -> None:
    ax.bar(range(3), [tog.loc[k, "return for risk"] for k in (ONE, PAST, ALL)], 0.6, color=[S.PALE, S.PALE, S.DARK])
    ax.set(xticks=range(3), xticklabels=["Typical flag", "Three proven", "All sixteen"], ylim=(0, 1.1), xlabel="Flags used", ylabel="Return for risk")


def fig_paths(ax) -> None:
    c = m.loc["2008":].cumsum()
    ax.plot(c.index, c, color=S.PALE, lw=0.6)
    ax.plot(c.index, c.mean(axis=1), color=S.DARK, lw=1.8)
    ax.axhline(0, color="black", lw=0.5)
    ax.set(ylabel="Cumulative return (%)", xticks=pd.to_datetime([f"{y}-01-01" for y in range(2008, 2027, 4)]))
    ax.set_xticklabels([str(y) for y in range(2008, 2027, 4)])


def page() -> dict:
    cases, paths = (json.loads((OUT / f"{k}.json").read_text()) for k in ("cases", "paths"))
    pc = lambda v, d=2: ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.{d}f}%"
    what = {"noa_at": "The company has built up assets that its cash flow hasn’t paid for.", "taccruals_at": "A large part of reported profit is estimates, not cash.", "dsale_dinv": "Unsold stock is rising faster than sales.", "at_gr1": "The company is growing its total assets quickly."}
    lesson = {"noa_at": "It had a good record before 2008 and has kept working since. It still spent long stretches going nowhere.",
              "taccruals_at": "The idea is sound, and its close cousin, profit not backed by cash, has worked. This version hasn’t. Small differences in how a flag is measured can matter a lot.",
              "dsale_dinv": "Its record to 2007 gave no reason to use it, yet it has been the most reliable flag of all since. Picking only proven flags would have missed it.",
              "at_gr1": "It looked promising, but has added almost nothing since. A decent record wasn’t enough."}
    game = []
    for c in cases:
        good = c["late_t"] >= 2
        game.append({"title": c["name"], "sub": what[c["flag"]],
                     "clues": [{"head": "What has it earned?", "text": "A month, from avoiding flagged companies.", "type": "bars", "unit": "%", "dec": 2, "lo": -.1, "hi": .5, "rows": [{"l": "1991 to 2007", "v": round(c["early"], 2)}], "label": "Average return to 2007"},
                               {"head": "Is that more than luck?", "text": "A t-statistic of 2 is the usual bar.", "type": "bars", "dec": 1, "plus": False, "rows": [{"l": "This flag", "v": round(c["early_t"], 1)}, {"l": "The usual bar", "v": 2.0, "c": "old"}], "label": "t-statistic to 2007"},
                               {"head": "Was it steady?", "text": "Total return up to the end of 2007.", "type": "lines", "series": [{"y": c["before"], "c": "deep", "w": 2, "dot": True}], "refs": [{"v": 0, "solid": True}], "xt": [[0, "1991"], [len(c["before"]) - 1, "2007"]], "label": "Total return from 1991 to 2007"}],
                     "right": good, "good": c["late"] > 0.1, "out": pc(c["late"]), "outsub": "a month from 2008 to 2025, before costs", "lesson": lesson[c["flag"]],
                     "path": {"y": c["after"], "refs": [{"v": 0, "solid": True}], "xt": [[0, "2008"], [len(c["after"]) - 1, "2025"]], "label": "Total return from 2008 to 2025"}})
    comb = m.loc["2008":].mean(axis=1).cumsum().iloc[2::3]
    allp = [0.0] + [round(v, 1) for v in comb]
    s = f.sort_values("late_t", ascending=False)
    n = len(allp) - 1
    T = lambda k, c: float(tog.loc[k, c])
    fams = list(dict.fromkeys(f["family"]))
    items = []
    for k, r in f.iterrows():
        b = {"x": r["early"], "y": r["late"], "hot": bool(r["worked_late"]), "name": r["name"], "text": f"{r['measure']}. Family: {r['family'].lower()}.",
             "chart": {"type": "lines", "series": [{"y": paths[k], "c": "deep", "w": 2, "dot": True}], "refs": [{"v": 0, "solid": True}], "xt": [[0, "2008"], [len(paths[k]) - 1, "2025"]], "label": f"Total return of {r['name']} since 2008"},
             "kv": [["1991 to 2007, a month", pc(r["early"])], ["2008 to 2025, a month", pc(r["late"])], ["t-statistic since 2008: " + f"{r['late_t']:.1f}".replace("-", "−"), "Worked" if r["worked_late"] else "Didn’t work", bool(r["worked_late"])]]}
        items += [{"id": f"{k}-{i}", "f": w, **b} for i, w in enumerate(("All", r["family"]))]
    return {
        "hero": {"lines": [paths[k] for k in m] + [allp], "label": "Total return of sixteen red flags since 2008", "caption": "What sixteen accounting red flags have earned in Australia since 2008. The average of all sixteen is in green."},
        "game": {"h2": "It’s the end of 2007. Would you use this red flag?", "read": "A red flag is a warning sign in a company’s accounts. You see each flag’s record on Australian shares up to 2007. Decide, then see <mark>the next eighteen years</mark>.",
                 "ask": "Would you use this flag?", "yes": "Yes, use it", "no": "No, leave it", "end": "A good call here means using a flag that went on to work clearly, or leaving one that didn’t. The four were picked to show one lesson each. All sixteen are below.", "cases": game},
        "sections": [
            {"h2": "Half of the flags have worked. Luck would give you none or one.", "read": f"Since 2008, <mark>{int(f['worked_late'].sum())} of 16 flags</mark> have clearly separated weaker companies from stronger ones. Flags about unsold stock did best.",
             "charts": [{"type": "bars", "unit": "%", "dec": 2, "wide": 270, "label": "Return of each flag since 2008", "key": [["go", "Worked"], ["old", "No clear evidence"]], "rows": [{"l": r["name"], "v": round(r["late"], 2), "c": "go" if r["worked_late"] else "old", "t": f"t-statistic {r['late_t']:.1f}"} for _, r in s.iterrows()],
                         "note": "Return a month from 2008 to 2025 from avoiding flagged companies, before costs. Ordered by strength of evidence."}]},
            {"h2": "One flag is a hint. Many flags are evidence.", "read": f"Using all sixteen together earned the same as a typical single flag, with <mark>less than half the risk</mark>. The worst fall was {abs(T(ALL, 'worst fall')):.0f}%, compared with {abs(T(ONE, 'worst fall')):.0f}%.",
             "charts": [{"h3": "Return for the risk taken", "sub": "Since 2008. Higher is better.", "type": "bars", "dec": 2, "plus": False, "label": "Return for risk", "rows": [{"l": "All sixteen flags together", "v": round(T(ALL, "return for risk"), 2), "c": "go"}, {"l": "Three flags proven by 2007", "v": round(T(PAST, "return for risk"), 2), "c": "old"}, {"l": "A typical single flag", "v": round(T(ONE, "return for risk"), 2), "c": "old"}]},
                        {"h3": "Worst fall", "sub": "Biggest drop from a high point, since 2008. Smaller is better.", "type": "bars", "unit": "%", "dec": 0, "plus": False, "label": "Worst fall", "rows": [{"l": "All sixteen flags together", "v": round(abs(T(ALL, "worst fall"))), "c": "go"}, {"l": "Three flags proven by 2007", "v": round(abs(T(PAST, "worst fall"))), "c": "old"}, {"l": "A typical single flag", "v": round(abs(T(ONE, "worst fall"))), "c": "old"}]}]},
            {"h2": "A good record told you little about the next one", "read": f"Three flags had proven themselves by 2007, and all three kept working. But so did <mark>five that had not</mark>. Choosing flags on past results would have left out some of the best.",
             "charts": [{"type": "lines", "h": 320, "ticks": [-50, 0, 50, 100], "unit": "%", "left": 58, "key": [["go", "All sixteen together"], ["deep", "Stock growing faster than sales"], ["old", "Large total accruals"]], "series": [{"y": paths["taccruals_at"], "c": "old"}, {"y": paths["dsale_dinv"], "c": "deep"}, {"y": allp, "c": "go", "w": 3}],
                         "xt": [[0, "2008"], [n * 5 // 18, "2013"], [n * 10 // 18, "2018"], [n, "2025"]], "label": "Total return of the best flag, the worst flag and the average", "note": "Total return since 2008, before costs. The best and worst flags are only clear afterwards. The average never depended on knowing."}]},
            {"h2": "Look up any flag", "read": "Further right: a better record up to 2007. Higher: worked better since. If the past were a good guide, the dots would climb from left to right. Green dots have worked since 2008.",
             "explore": {"filters": ["All"] + fams, "start": "All", "items": items, "yt": [-0.2, 0, 0.2, 0.4], "ydec": 1, "yunit": "%", "left": 58, "y0": -.3, "y1": .58, "x0": -.62, "x1": .5, "xline": 0, "xt": [], "xlab": "Better record from 1991 to 2007 →", "top": "Return a month since 2008", "label": "Flags by earlier and later return", "chart": {"h": 170}}}],
        "foot": ["Olivia Zhen, Bachelor of Advanced Computing and Commerce, University of Sydney.", "Independent student research. Not affiliated with or endorsed by any company. Not investment advice. Results are averages across many companies and say nothing about any single one.",
                 "Source: Jensen, Kelly and Pedersen, Global Factor Data, Australia (CC BY-NC 4.0). Data to December 2025. The choice of flags, tests and averages are the author's own."]}


if __name__ == "__main__":
    S.figures(fig_a, fig_b, fig_paths)
    S.build("Which red flags are worth watching?", "Sixteen warning signs in company accounts, tested on Australian listed companies. The best one is hard to pick. You may not need to.", page(), numbers(),
            {"fig:results": r"\subsection{Using Flags Together}", "fig:case": r"\section{Discussion}"},
            {"fig_results_a": "Earlier returns say little about later returns", "fig_results_b": "All sixteen flags together give the best return for risk", "fig_case": "Cumulative return of each flag and of their average since 2008"})
