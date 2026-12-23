"""
Build the paper and the interactive page from the pipeline's outputs. Every number in both comes from outputs/.

Run after the pipeline:  python build_site.py      (needs LaTeX with the acmart class, and pandoc)
"""

import json
from pathlib import Path

import pandas as pd

import site_tools as S

OUT = Path("outputs")
everything = pd.read_csv(OUT / "signals.csv", index_col="signal")
sig = everything[everything["after"] < 3]                    # the one outlying signal is left out, as in 2_checks.py
chk = pd.read_csv(OUT / "checks.csv").set_index(["era", "check", "group"])
score = pd.read_csv(OUT / "score.csv").set_index(["era", "checks passed"])
decay = pd.read_csv(OUT / "decay.csv")
groups = pd.read_csv(OUT / "groups.csv", index_col="group")
fc = pd.read_csv(OUT / "forecast.csv", index_col="model")["squared error"]
rob = pd.read_csv(OUT / "robust.csv")
ROB = {"as written": "Main specification", "t of at least 2": "$t$ of at least 2", "t of at least 4": "$t$ of at least 4", "net return above 0": "Net return above 0", "net return above 0.5%": r"Net return above 0.5\%", "kept a quarter": "Kept a quarter",
       "kept three quarters": "Kept three quarters", "last ten years only": "Returns since 2016 only", "without momentum": "Excluding momentum", "with the outlying signal": "Including excluded signal", "middle signal, not average": "Median instead of mean"}


def numbers() -> dict:
    f2, i0 = lambda v: f"{v:.2f}" if v >= 0 else f"$-${abs(v):.2f}", lambda v: str(int(round(v)))
    span = lambda r: f"[{f2(r['low'])}, {f2(r['high'])}]"
    al, rest = chk.loc[("all", "all signals", "all")], lambda q, c="after": q.loc[q["passed"] < 3, c].mean()
    n = {"n": len(sig), "nall": len(everything), "out": f"{everything['after'].max():.1f}", "ng": sig["group"].nunique(), "orig": f2(al["original"]), "after": f2(al["after"]), "wait": f2(sig["waiting"].mean()), "kept": i0(al["kept %"]), "net": f2(al["after net"]),
         "k1": i0(decay["share_of_original"].iloc[0]), "k4": i0(decay["share_of_original"].iloc[-1]), "lose_p": i0(chk.loc[("all", "real", "passed"), "lost money %"]), "lose_f": i0(chk.loc[("all", "real", "failed"), "lost money %"]),
         "n3": i0(score.loc[("all", "3"), "signals"]), "g3n": f2(score.loc[("all", "3"), "after net"]), "grestn": f2(rest(sig, "after_net")), "k3": i0(score.loc[("all", "3"), "kept %"]),
         "m0": f"{fc['average only']:.3f}", "m1": f"{fc['original return']:.3f}", "m2": f"{fc['original return and checks']:.3f}", "with": f2(rob.set_index("choice").loc["with the outlying signal", "passed all"])}
    for pre, era, q in (("", "all", sig), ("e", "early", sig[sig["era"] == "early"]), ("l", "late", sig[sig["era"] == "late"])):
        g = "g" if not pre else pre
        d = score.loc[(era, "3 minus the rest")]
        n[f"{g}3"], n[f"{g}rest"], n[f"{pre}d3"], n[f"{pre}i3"] = f2(score.loc[(era, "3"), "after"]), f2(rest(q)), f2(d["after"]), span(d)
    for k, c in (("r", "real"), ("w", "worth"), ("k", "working")):
        d = chk.loc[("all", c, "difference")]
        n |= {f"g_{k}p": f2(chk.loc[("all", c, "passed"), "after"]), f"g_{k}f": f2(chk.loc[("all", c, "failed"), "after"]), f"d_{k}": f2(d["after"]), f"i_{k}": span(d)}
    n["robust"] = "\n".join(f"{ROB[r['choice']]} & {int(r['passing'])} & {f2(r['passed all'])} & {f2(r['the rest'])} \\\\" for _, r in rob.iterrows()) + "\n"
    # sentences in the paper that would be wrong if the results changed
    assert (rob["passed all"] > rob["the rest"]).all() and chk.loc[("all", "working", "difference"), "low"] < 0 < score.loc[("all", "3 minus the rest"), "low"]
    assert score.loc[("early", "3 minus the rest"), "low"] < 0 and fc["original return and checks"] > fc["original return"] < fc["average only"]
    assert chk.loc[("all", "real", "failed"), "lost money %"] > 3 * chk.loc[("all", "real", "passed"), "lost money %"] and groups.loc[["profitability", "external financing"], "kept %"].min() > 80 and abs(groups.loc["investment alt", "after"]) < 0.01
    return n


def fig_a(ax) -> None:
    for dx, era, c, l in ((-0.19, "early", S.PALE, "Published to 2004"), (0.19, "late", S.DARK, "Published from 2005")):
        ax.bar([i + dx for i in range(4)], [score.loc[(era, str(k)), "after"] for k in range(4)], 0.36, color=c, label=l)
    ax.legend(frameon=False, loc="upper left", handlelength=1, handleheight=1, borderaxespad=0)
    ax.set(xticks=range(4), ylim=(0, 0.58), xlabel="Checks passed", ylabel="Return after (% a month)")


def fig_b(ax) -> None:
    ax.bar(range(4), decay["share_of_original"], 0.6, color=S.DARK)
    ax.axhline(100, color="black", lw=0.6, ls=(0, (4, 3)))
    ax.text(3.45, 96, "Original return", ha="right", va="top")
    ax.set(xticks=range(4), xticklabels=["1–5", "6–10", "11–15", "16–20"], ylim=(0, 112), xlabel="Years since publication", ylabel="Share of original (%)")


def fig_scatter(ax) -> None:
    for q, c, z in ((sig[sig["passed"] < 3], S.PALE, 1), (sig[sig["passed"] == 3], S.DARK, 2)):
        ax.scatter(q["original_t"], q["after"], s=7, color=c, zorder=z, linewidths=0)
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(3, color="black", lw=0.6, ls=(0, (1, 2)))
    ax.set(xlim=(-2.5, 15), ylim=(-0.8, 1.7), xlabel="Original $t$-statistic", ylabel="Return after (% a month)")


def page() -> dict:
    cases = json.loads((OUT / "cases.json").read_text())
    pc = lambda v, d=2: ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.{d}f}%"
    title = {"BMdec": "Cheap shares beat expensive ones", "NOA": "Avoid companies with bloated balance sheets", "Illiquidity": "Shares that are hard to trade earn more", "GP": "Buy the most profitable companies"}
    lesson = {"BMdec": "It passed every check and kept more than half of its return for over thirty years. It had long losing spells on the way, which is hard to see in an average.",
              "NOA": "This one passed everything, with some of the strongest evidence of any signal, and then earned almost nothing. The checks improve the odds. They can’t rule this out.",
              "Illiquidity": "The original evidence was just below the bar, and the signal had already stopped working by the time the paper came out. Two warnings, and both were right.",
              "GP": "The evidence looked thin on publication day, so the first check turned it away. It went on to be one of the strongest signals of the period. Careful rules sometimes cost you a winner."}
    game = []
    for c in cases:
        good = c["after"] > 0.25
        game.append({"title": title[c["signal"]], "sub": f"Published in {c['published']} by {c['authors']}. You are reading it that year.",
                     "clues": [{"head": "Is the evidence strong?", "ok": c["real"], "type": "bars", "plus": False, "dec": 1, "rows": [{"l": "This signal’s t-statistic", "v": round(c["original_t"], 1)}, {"l": "The bar for a new signal", "v": 3.0, "c": "old"}], "label": "t-statistic against the bar of 3"},
                               {"head": "Does it beat its costs?", "ok": c["worth"], "type": "bars", "unit": "%", "plus": False, "dec": 2, "rows": [{"l": "Return a month, after costs", "v": round(c["original"] - c["cost"], 2)}, {"l": "The least worth having", "v": 0.25, "c": "old"}], "label": "Return after costs"},
                               {"head": "Did it keep working?", "ok": c["working"], "type": "bars", "unit": "%", "plus": False, "dec": 2, "rows": [{"l": "In the original study", "v": round(c["original"], 2), "c": "old"}, {"l": "From then until publication", "v": round(c["waiting"], 2)}], "label": "Return in the original study and before publication"}],
                     "right": good, "good": good, "out": pc(c["after"]), "outsub": f"a month from {c['published'] + 1} to {c['last_year']}, before costs", "lesson": lesson[c["signal"]],
                     "path": {"y": c["path"], "refs": [{"v": 0, "solid": True}], "xt": [[0, str(c["published"] + 1)], [len(c["path"]) - 1, str(c["last_year"])]], "label": "Total return after publication, adding up each month"}})
    al, f = chk.loc[("all", "all signals", "all")], sig
    pick = groups[groups.index != "other"].sort_values("after", ascending=False)
    nice = {"external financing": "Raising money", "investment alt": "Investment, other measures", "sales growth": "Sales growth", "asset composition": "Type of assets", "liquidity": "Ease of trading"}
    gname = lambda g: nice.get(g, g[:1].upper() + g[1:])
    filt = {"All": None, "Passed all three": None, "Valuation": "valuation", "Momentum": "momentum", "Profitability": "profitability", "Investment": "investment", "Accruals": "accruals"}
    items = []
    for s, q in f.iterrows():
        base = {"x": round(q["original_t"], 2), "y": round(q["after"], 3), "hot": bool(q["passed"] == 3), "name": q["name"][:1].upper() + q["name"][1:], "text": f"{q['authors']}, {int(q['published'])}. Based on {gname(q['group']).lower()}." if q["group"] != "other" else f"{q['authors']}, {int(q['published'])}.",
                "chart": {"type": "bars", "unit": "%", "dec": 2, "rows": [{"l": "Original study, a month", "v": round(q["original"], 2), "c": "old"}, {"l": "After publication, a month", "v": round(q["after"], 2)}], "label": "Return before and after publication"},
                "kv": [[f"t-statistic {q['original_t']:.1f}, needs 3", "Strong" if q["real"] else "Weak", bool(q["real"])], ["Return after costs", "Enough" if q["worth"] else "Too small", bool(q["worth"])], ["Kept working until published", "Yes" if q["working"] else "No", bool(q["working"])]]}
        where = ["All"] + (["Passed all three"] if q["passed"] == 3 else []) + [k for k, v in filt.items() if v and v == q["group"]]
        items += [{"id": f"{s}-{i}", "f": w, **base} for i, w in enumerate(where)]
    lost = [chk.loc[("all", "real", g), "lost money %"] for g in ("passed", "failed")]
    return {
        "hero": {"dots": [[min(q["original_t"], 12), max(min(q["after"], 1.4), -.8), bool(q["passed"] == 3)] for _, q in f.iterrows()], "r": 4, "label": "Each signal by strength of evidence and later return", "caption": "Every dot is a published signal. Further right: stronger evidence. Higher: earned more afterwards. Green passed all three checks."},
        "game": {"h2": "It’s publication day. Would you use this signal?", "read": f"These four signals were published in leading journals. You see only what a reader could have known that year. Then see what happened next, using <mark>data to the end of {cases[0]['last_year']}</mark>.",
                 "ask": "Would you use it?", "yes": "Yes, use it", "no": "No, leave it", "end": "A good call here means using a signal that went on to earn more than 0.25% a month, or leaving one that didn’t. The four were picked to show one lesson each. The averages below are the evidence.", "cases": game},
        "sections": [
            {"h2": "Expect less than half of what the paper promised", "read": f"Across <mark>{len(f)} published signals</mark>, the average return fell from {al['original']:.2f}% a month in the original study to <mark>{al['after']:.2f}%</mark> after publication. Most of the drop came straight away.",
             "charts": [{"h3": "How much of the return is left?", "sub": "Share of the original return, by years since publication.", "type": "bars", "unit": "%", "dec": 0, "plus": False, "hi": 100, "label": "Share of the original return left",
                         "rows": [{"l": f"Years {a} to {a + 4}", "v": round(v), "c": "go"} for a, v in zip(decay["first_year"], decay["share_of_original"])]},
                        {"h3": "What if trading costs more?", "sub": "Move the slider to change the cost of buying or selling $100 of shares.", "type": "bars", "unit": "%", "dec": 2, "lo": -.45, "hi": .4, "label": "Return after costs",
                         "slider": {"min": 0, "max": 0.5, "step": 0.05, "value": 0.2, "times": 1, "dec": 2, "name": "Cost of trading 100 dollars of shares", "text": "Cost: <b>${v}</b> for every $100 traded"},
                         "rows": [{"l": "Passed all three checks", "v": round(f.loc[f["passed"] == 3, "after"].mean(), 3), "k": round(f.loc[f["passed"] == 3, "cost"].mean() / .2, 4)}, {"l": "Everything else", "v": round(f.loc[f["passed"] < 3, "after"].mean(), 3), "k": round(f.loc[f["passed"] < 3, "cost"].mean() / .2, 4)}],
                         "note": "Average return a month after publication and after costs. Assumes half the shares are replaced each time a signal is updated."}]},
            {"h2": "Three checks, all possible on publication day", "read": f"Signals passing all three went on to earn <mark>{score.loc[('all', '3'), 'after']:.2f}%</mark> a month, against {f.loc[f['passed'] < 3, 'after'].mean():.2f}% for the rest. It held for older and newer papers. But most of the advantage came from starting higher, not from fading less.",
             "charts": [{"type": "cols", "unit": "%", "dec": 2, "plus": False, "label": "Return after publication by checks passed", "key": [["old", "Published up to 2004"], ["go", "Published from 2005"]],
                         "groups": [{"l": l, "s": s, "v": [score.loc[(e, k), "after"] for e in ("early", "late")], "t": [f"{int(score.loc[(e, k), 'signals'])} signals" for e in ("early", "late")]} for k, l, s in (("0", "None passed", "None"), ("1", "One", "One"), ("2", "Two", "Two"), ("3", "All three", "Three"))],
                         "note": "Average return a month after publication, before costs."}]},
            {"h2": "Weak evidence is the clearest warning", "read": f"When the original evidence missed the bar, <mark>{lost[1]:.0f}% of signals</mark> lost money after publication. When it cleared the bar, only <mark>{lost[0]:.0f}%</mark> did. The kind of signal matters too.",
             "charts": [{"h3": "Signals that lost money", "sub": "Share with a negative return after publication.", "type": "bars", "unit": "%", "dec": 0, "plus": False, "label": "Share of signals that lost money", "rows": [{"l": "Weak evidence (t below 3)", "v": round(lost[1]), "c": "bad"}, {"l": "Strong evidence (t of 3 or more)", "v": round(lost[0]), "c": "go"}]},
                        {"h3": "Which kinds lasted?", "sub": "Average return a month after publication: the four best and four worst kinds.", "type": "bars", "unit": "%", "dec": 2, "label": "Return after publication by kind of signal",
                         "rows": [{"l": gname(g), "v": round(r["after"], 2), "c": "go" if i < 4 else "old", "t": f"{int(r['signals'])} signals"} for i, (g, r) in enumerate(pd.concat([pick.head(4), pick.tail(4)]).iterrows())]}]},
            {"h2": "Look up any signal", "read": "Each dot is a published signal. To the right of the dashed line, the original evidence was strong. Above zero, it kept making money. Green dots passed all three checks.",
             "explore": {"filters": list(filt), "start": "All", "items": items, "yt": [-0.5, 0, 0.5, 1, 1.5], "ydec": 1, "yunit": "%", "left": 58, "y0": -.8, "y1": 1.7, "x0": -2.5, "x1": 15, "xline": 3, "xt": [0, 3, 6, 9, 12, 15], "xlab": "Strength of the original evidence (t-statistic)", "top": "Return a month after publication", "label": "Signals by strength and later return"}}],
        "foot": ["Olivia Zhen, Bachelor of Advanced Computing and Commerce, University of Sydney.", "Independent student research. Not affiliated with or endorsed by any company. Not investment advice.",
                 "Source: Chen and Zimmermann, Open Source Cross-Sectional Asset Pricing, October 2026 release (CC BY 4.0). US shares. Checks, costs and averages are the author's own calculations."]}


if __name__ == "__main__":
    S.figures(fig_a, fig_b, fig_scatter)
    S.build("Which trading signals keep working?", "Researchers have published hundreds of ways to pick shares. Most fade once everyone knows. Three checks help find the better ones.", page(), numbers(),
            {"fig:results": r"\subsection{Combined Checks}", "fig:case": "This can be tested as a forecast"},
            {"fig_results_a": "Returns after publication rise with checks passed", "fig_results_b": "Signals keep about half their original return", "fig_case": "Original strength against later return, one dot per signal"})
