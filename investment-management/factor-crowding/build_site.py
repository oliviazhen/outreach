"""
Build the paper and the interactive page from the pipeline's outputs. Every number in both comes from outputs/.

Run after the pipeline:  python build_site.py      (needs LaTeX with the acmart class, and pandoc)
"""

import json
from pathlib import Path

import pandas as pd

import site_tools as S

OUT = Path("outputs")
st = pd.read_csv(OUT / "states.csv").set_index(["period", "state"])
tests = pd.read_csv(OUT / "tests.csv", dtype={"months ahead": str}).set_index(["period", "months ahead"])
rivals = pd.read_csv(OUT / "rivals.csv").set_index(["period", "warning sign"])
both = pd.read_csv(OUT / "both.csv").set_index(["period", "predicting"])
groups = pd.read_csv(OUT / "groups.csv", index_col="group")
rob = pd.read_csv(OUT / "robust.csv").pivot(index="choice", columns="period")
panel = pd.read_csv(OUT / "panel.csv", parse_dates=["date"])
value = panel[(panel["group"] == "Value") & (panel["date"] >= "2016")].set_index("date")
clean = json.loads((OUT / "cleaning.json").read_text())
ROB = {"as written": "Main specification", "top tenth": "Top tenth instead of top fifth", "top third": "Top third instead of top fifth", "large groups only": "Groups with eight or more signals", "without momentum": "Excluding momentum",
       "without 2008, 2009 and 2020": "Excluding 2008, 2009 and 2020"}
BAD = "bad outcome, points"


def numbers() -> dict:
    f2, f1 = lambda v: f"{v:.2f}" if v >= 0 else f"$-${abs(v):.2f}", lambda v: f"{v:.1f}" if v >= 0 else f"$-${abs(v):.1f}"
    n = {"nsig": clean["signals"], "countries": 93, "bt": f1(st.loc[("late", "tight"), "bad %"]), "bn": f1(st.loc[("late", "normal"), "bad %"])}
    for k, p in (("e", "early"), ("l", "late")):
        n |= {f"r{k}": f2(tests.loc[(p, "6"), "difference"]), f"r{k}t": f1(tests.loc[(p, "6"), "t"]), f"v{k}": f2(rivals.loc[(p, "co_movement"), "volatility difference"]),
              f"g{k}": f2(both.loc[(p, "next_vol"), "co_movement effect"]), f"g{k}t": f1(both.loc[(p, "next_vol"), "co_movement t"])}
    n |= {"be": f1(tests.loc[("early", BAD), "difference"]), "bet": f1(tests.loc[("early", BAD), "t"]), "bd": f1(tests.loc[("late", BAD), "difference"]), "bdt": f1(tests.loc[("late", BAD), "t"]),
          "vet": f1(rivals.loc[("early", "co_movement"), "volatility t"]), "vt": f1(rivals.loc[("late", "co_movement"), "volatility t"])}
    n["robust"] = "\n".join(f"{ROB[c]} & " + " & ".join(f"{f2(rob.loc[c, ('difference', p)])} ({f1(rob.loc[c, ('t', p)])})" for p in ("early", "late")) + r" \\" for c in ROB) + "\n"
    # sentences in the paper that would be wrong if the results changed
    assert (rob["difference"] > 0).all().all() and rob["t"].max().max() < 1.96 and rivals.loc[("late", "co_movement"), "volatility t"] > 3 and both.loc[("late", "next_vol"), "co_movement t"] > 2
    assert groups.loc["Quality", "tight minus others"] < -0.3 and (groups.loc[["Value", "Investment", "Momentum"], "tight minus others"] > 0.2).all() and abs(tests.loc[("late", BAD), "t"]) < 1
    return n


def three(ax, col: str, top: float, label: str) -> None:
    ax.bar(range(3), [st.loc[("late", s), col] for s in ("loose", "normal", "tight")], 0.6, color=[S.PALE, S.PALE, S.DARK])
    ax.set(xticks=range(3), xticklabels=["Loose", "Normal", "Tight"], ylim=(0, top), xlabel="Co-movement", ylabel=label)


def fig_value(ax) -> None:
    ret = pd.read_csv("data_clean/monthly.csv", index_col="date", parse_dates=True)["Value"].loc["2016":].cumsum()
    ax.set_axis_off()
    years = range(2016, 2027, 2)
    for y, x, lim, ticks, label in ((0.56, value["co_movement"], (0, 0.85), [0, 0.4, 0.8], "Co-movement"), (0, ret, (-15, 30), [0, 20], "Return (%)")):
        b = ax.inset_axes([0, y, 1, 0.44])
        b.plot(value.index if y else x.index, x, color=S.DARK, lw=1.2)
        b.axhline(0, color="black", lw=0.6)
        b.set(ylim=lim, yticks=ticks, ylabel=label, xticks=pd.to_datetime([f"{k}-01-01" for k in years]))
        b.set_xticklabels([str(k) for k in years] if y == 0 else [])
        b.yaxis.set_label_coords(-0.13, 0.5)


def page() -> dict:
    cases, today = (json.loads((OUT / f"{f}.json").read_text()) for f in ("cases", "today"))
    what = {"Value": "Shares that look cheap against their accounts", "Momentum": "Shares that have been rising", "Quality": "Companies with strong, steady profits", "Investment": "Companies that aren’t expanding fast", "Low Risk": "Shares with small price swings",
            "Size": "Smaller companies", "Profitability": "The most profitable companies", "Profit Growth": "Companies with growing profits", "Accruals": "Profits backed by cash", "Debt Issuance": "Companies not taking on debt",
            "Low Leverage": "Companies with little debt", "Seasonality": "Shares that tend to do well at this time of year", "Short-Term Reversal": "Shares that fell last month"}
    lesson = ["Here the warning came true. Value lost steadily through the first half of 2008. This is the kind of episode that gives crowding its reputation.",
              "Momentum signals had never been more tightly linked, and they went on to have one of their best six months. Selling on the warning would have been costly.",
              "There was no warning this time. The signals were moving loosely, and the group still lost. Calm co-movement isn’t a promise of safety.",
              "Value looked as tightly linked as it had before the 2008 fall. This time it was followed by one of its strongest runs."]
    pc = lambda v: ("+" if v > 0 else "−") + f"{abs(v):.1f}%"
    game = []
    for c, l in zip(cases, lesson):
        good = c["next"] > 0
        game.append({"title": f"{c['group']}, {c['date']}", "sub": f"{what[c['group']]}. You hold this group of signals.",
                     "clues": [{"head": "How tightly do they move?", "text": f"Higher than {c['rank']}% of its own past.", "type": "lines", "series": [{"y": c["history"], "c": "deep", "dot": True, "w": 2}], "refs": [{"v": c["usual"], "l": "Usual level", "below": True}], "xt": [[0, "5 years ago"], [len(c["history"]) - 1, "Now"]], "label": "Co-movement over the past five years"},
                               {"head": "How much does it swing?", "text": f"Higher than {c['vol_rank']}% of its own past.", "type": "bars", "unit": "%", "plus": False, "rows": [{"l": "Swings now, a year", "v": c["vol"]}, {"l": "Usual swings", "v": c["vol_usual"], "c": "old"}], "label": "Volatility now and usually"},
                               {"head": "How has it done?", "text": "Return over the past year.", "type": "bars", "unit": "%", "lo": -20, "hi": 20, "rows": [{"l": "Past 12 months", "v": c["past"]}], "label": "Return over the past year"}],
                     "right": not good, "good": good, "out": pc(c["path"][-1]), "outsub": "over the next six months, before costs", "lesson": l,
                     "path": {"y": c["path"], "refs": [{"v": 0, "solid": True}], "xt": [[0, "Decision"], [len(c["path"]) - 1, "6 months later"]], "label": "Return over the next six months"}})
    L = lambda s, c: float(st.loc[("late", s), c])
    v = value["co_movement"]
    ret = pd.read_csv("data_clean/monthly.csv", index_col="date", parse_dates=True)["Value"].loc["2016":].cumsum()
    yr = lambda y: next(i for i, d in enumerate(v.index) if d.year == y)
    xt = [[0, "2016"], [yr(2018), "2018"], [yr(2020), "2020"], [yr(2022), "2022"], [len(v) - 1, "2025"]]
    g = groups.sort_values("tight minus others", ascending=False)["tight minus others"]
    items = [{"id": q["group"], "x": q["rank"], "y": q["past"], "hot": q["state"] == "tight", "name": q["group"], "text": f"{what[q['group']]}. Made up of {q['signals']} signals.",
              "chart": {"type": "lines", "series": [{"y": q["history"], "c": "deep", "dot": True, "w": 2}], "xt": [[0, "2016"], [len(q["history"]) - 1, "2025"]], "label": f"Co-movement in {q['group']} over ten years"},
              "kv": [["Co-movement now", f"higher than {q['rank']}% of its past"], ["Swings now", f"higher than {q['vol_rank']}% of its past"], ["Return over the past year", pc(q["past"])]]} for q in today["groups"]]
    tight = [q["group"] for q in today["groups"] if q["state"] == "tight"]
    order = [q["history"] for q in today["groups"] if q["group"] != "Value"] + [next(q["history"] for q in today["groups"] if q["group"] == "Value")]
    return {
        "hero": {"lines": order, "label": "Co-movement of 13 groups of signals over ten years", "caption": "How tightly 13 groups of Australian share signals have moved together since 2016. Value is in green."},
        "game": {"h2": "The signals are bunching up. Would you sell?", "read": f"When related signals start moving as one, many investors worry that a trade has become crowded. Here are four real moments from <mark>{len(set(panel['date'])) // 12} years</mark> of Australian data. Decide, then see the next six months.",
                 "ask": "Would you sell the position?", "yes": "Yes, sell", "no": "No, keep it", "end": "These four were picked to show that the warning can go either way. The averages below, across every group and month, are the evidence.", "cases": game},
        "sections": [
            {"h2": "A rougher ride, not a loss", "read": f"Since 2008, groups that were moving tightly together were followed by a very poor six months <mark>{L('tight', 'bad %'):.0f}% of the time</mark>, about the same as the {L('normal', 'bad %'):.0f}% in normal months. What did change was how much they swung.",
             "charts": [{"h3": "Were bad outcomes more common?", "sub": "How often the next six months were among the group’s worst tenth.", "type": "bars", "unit": "%", "dec": 0, "plus": False, "label": "Share of poor outcomes", "rows": [{"l": f"After {s} months", "v": round(L(s, "bad %"), 1), "c": "go" if s == "tight" else "old", "t": f"{int(L(s, 'group-months')):,} group-months"} for s in ("tight", "normal", "loose")]},
                        {"h3": "Were returns lower?", "sub": "Average return a month over the next six months.", "type": "bars", "unit": "%", "dec": 2, "label": "Average return afterwards", "rows": [{"l": f"After {s} months", "v": round(L(s, "next return"), 2), "c": "go" if s == "tight" else "old"} for s in ("tight", "normal", "loose")]},
                        {"h3": "Did they swing more?", "sub": "Size of monthly swings over the next six months.", "type": "bars", "unit": "%", "dec": 1, "plus": False, "label": "Volatility afterwards", "rows": [{"l": f"After {s} months", "v": round(L(s, "next volatility"), 2), "c": "go" if s == "tight" else "old"} for s in ("tight", "normal", "loose")]}]},
            {"h2": "What happened to value", "read": f"Value was the weak spot in the period often called the quant winter. Its signals were already tightly linked by late 2018, and it fell <mark>{abs(ret.loc['2020-12'].iloc[0] - ret.loc['2018-12'].iloc[0]):.0f}%</mark> over the next two years. They were tighter still at the end of 2020, just before it gained <mark>{ret.loc['2022-12'].iloc[0] - ret.loc['2020-12'].iloc[0]:.0f}%</mark>.",
             "charts": [{"h3": "How tightly value signals moved together", "sub": "Average correlation over the past six months.", "type": "lines", "h": 270, "ticks": [0.2, 0.4, 0.6, 0.8], "tdec": 1, "left": 38, "lo": 0.1, "hi": 0.85, "series": [{"y": [round(q, 3) for q in v], "c": "deep"}], "xt": xt, "label": "Co-movement of value signals"},
                        {"h3": "What value earned", "sub": "Total return since the start of 2016, before costs.", "type": "lines", "h": 270, "ticks": [-10, 0, 10, 20], "unit": "%", "left": 50, "series": [{"y": [round(q, 1) for q in ret], "c": "go"}], "xt": xt, "label": "Cumulative return of value"}]},
            {"h2": "Some groups differ, but not in one direction", "read": "After tight months, value and momentum did better than usual and quality did worse. With 13 groups, some differences like these will appear by chance.",
             "charts": [{"type": "bars", "unit": "%", "dec": 2, "wide": 170, "label": "Difference in return after tight months by group", "rows": [{"l": k, "v": round(x, 2), "c": "go" if x > 0 else "bad", "t": f"{int(groups.loc[k, 'tight months'])} tight months"} for k, x in g.items() if groups.loc[k, "tight months"] >= 60],
                         "note": "Return a month over the next six months, after tight co-movement compared with other times, since 1996. Groups with at least 60 tight months."}]},
            {"h2": f"Where things stood at the end of {today['date'].split()[-1]}", "read": f"{len(tight)} of 13 groups were moving unusually tightly: {', '.join(tight[:-1])} and {tight[-1]}. On this evidence, that points to bigger swings, not to losses. Select a group to see its history.",
             "explore": {"items": items, "yt": [-20, -10, 0, 10, 20], "yunit": "%", "left": 56, "x0": 0, "x1": 104, "xline": 80, "xt": [0, 20, 40, 60, 80, 100], "xunit": "%", "xlab": "Co-movement, compared with its own past", "top": "Return over the past year", "label": "Groups by co-movement and past return", "chart": {"h": 180}}}],
        "foot": ["Olivia Zhen, Bachelor of Advanced Computing and Commerce, University of Sydney.", "Independent student research. Not affiliated with or endorsed by any company. Not investment advice.",
                 "Source: Jensen, Kelly and Pedersen, Global Factor Data, Australia (CC BY-NC 4.0). Data to December 2025. Co-movement and results are the author's own calculations."]}


if __name__ == "__main__":
    S.figures(lambda ax: three(ax, "bad %", 16, "Very poor outcomes (%)"), lambda ax: three(ax, "next volatility", 2.3, "Volatility (% a month)"), fig_value)
    S.build("When signals move together, should you worry?", "Investors watch for trades that have become crowded. In Australia, signals bunching together has warned of bigger swings, but not of losses.", page(), numbers(),
            {"fig:results": r"\subsection{Volatility}", "fig:case": r"\subsection{Sensitivity Analysis}"},
            {"fig_results_a": "Poor outcomes are about as common after tight months", "fig_results_b": "Volatility is higher after tight months", "fig_case": "Co-movement of value signals and their cumulative return since 2016"})
