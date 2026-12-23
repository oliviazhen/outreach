"""
Build the paper and the interactive page from the pipeline's outputs. Every number in both comes from outputs/.

Run after the pipeline:  python build_site.py      (needs LaTeX with the acmart class, and pandoc)
"""

import json
from pathlib import Path

import pandas as pd

import site_tools as S

OUT, FIRST = Path("outputs"), Path("../bond-mispricing/outputs")          # FIRST: the Commonwealth study these rules came from
MOD = {"ns": "Nelson-Siegel", "sv": "Svensson", "spline": "Spline", "near": "Neighbours"}
NAMES = {"as written": "Main specification", "signal 1.5bp": r"Threshold 1.5\,bp", "signal 3bp": r"Threshold 3\,bp", "Nelson-Siegel signal": "Nelson--Siegel signals", "spline signal": "Spline signals",
         "neighbours signal": "Neighbour signals", "without 2020-21": "Excluding 2020--2021", "NSW, VIC and QLD only": "Three largest states", "held 21 days": "Held 21 days", "held 126 days": "Held 126 days"}

chk = pd.read_csv(OUT / "checks.csv").set_index(["check", "group"])
score = pd.read_csv(OUT / "score.csv").set_index("checks passed")
states = pd.read_csv(OUT / "states.csv", index_col="state")
spread = pd.read_csv(OUT / "spreads.csv", parse_dates=["date"])
spread = spread[spread["years"] == 10].set_index("date")
path = pd.read_csv(OUT / "path.csv", index_col="days")["open %"]
rob = pd.read_csv(OUT / "robust.csv")
delay = pd.read_csv(OUT / "delay.csv").set_index(["days held", "start"])["average bp"]
clean = json.loads((OUT / "cleaning.json").read_text())
c_agree = pd.read_csv(FIRST / "real_agreement.csv").set_index(["period", "group"])["average bp"]["test"]
c_stuck = pd.read_csv(FIRST / "fading_stuck.csv").set_index(["period", "group"])["average bp"]["test"]
A = "average bp"


def numbers() -> dict:
    f2, i0, t1 = lambda v: f"{v:.2f}".replace("-", "$-$"), lambda v: f"{int(round(v)):,}", lambda v: f"{v:.1f}".replace("-", "$-$")
    days = pd.read_csv(OUT / "curve_days.csv", index_col="state").iloc[:, 0]
    n = {"nbonds": clean["bonds"], "ndays": f"{clean['days']:,}", "nspikes": clean["errors_blanked"], "dNSW": i0(days["NSW"]), "dTAS": i0(days["TAS"]),
         "n_all": i0(chk.loc[("all signals", "all"), "trades"]), "g_all": f2(chk.loc[("all signals", "all"), A]), "t_all": t1(chk.loc[("all signals", "all"), "t"]), "won": i0(chk.loc[("all signals", "all"), "won %"]),
         "cg_all": f2(c_agree["all signals"]), "cd_r": f2(c_agree["agree minus disagree"]), "cd_k": f2(c_stuck["moving minus stuck"]), "smin": f2(states[A].min()), "smax": f2(states[A].max()), "same": f2(delay[(63, "signal day")]),
         "stuck": i0(chk.loc[("working", "failed"), "share %"]), "open": i0(path.iloc[-1]), "g_hi": f2(score.loc["2 or 3", A]), "g_lo": f2(score.loc["0 or 1", A]),
         "d_hi": f2(score.loc["2 or 3 minus 0 or 1", A]), "t_hi": t1(score.loc["2 or 3 minus 0 or 1", "t"]), "d_kabs": f2(abs(chk.loc[("working", "passed minus failed"), A]))}
    for k, c in (("r", "real"), ("w", "worth"), ("k", "working")):
        for q, g in (("p", "passed"), ("f", "failed")):
            n[f"n_{k}{q}"], n[f"g_{k}{q}"] = i0(chk.loc[(c, g), "trades"]), f2(chk.loc[(c, g), A])
        n[f"d_{k}"], n[f"t_{k}"] = f2(chk.loc[(c, "passed minus failed"), A]), t1(chk.loc[(c, "passed minus failed"), "t"])
    n["tm_k"] = f"{chk.loc[('working', 'passed minus failed'), 't']:.1f}"          # used inside maths, where a hyphen is already a minus
    n["robust"] = "\n".join(f"{NAMES[r['choice']]} & {f2(r['all'])} & {f2(r['agree'])} & {f2(r['disagree'])} & {t1(r['agree t'])} \\\\" for _, r in rob.iterrows()) + "\n"
    assert (states["agree bp"] > states["disagree bp"]).all(), "the paper says agreement helps in every state"
    assert (rob["agree"] > rob["disagree"]).all() and (states[A] > 0).all() and rob["all"].iloc[0] < 2
    return n


def fig_a(ax) -> None:
    for i, (yes, no) in enumerate(((c_agree["models agree"], c_agree["models disagree"]), (chk.loc[("real", "passed"), A], chk.loc[("real", "failed"), A]))):
        for dx, v, c, l in ((-0.19, yes, S.DARK, "Models agree"), (0.19, no, S.PALE, "Models disagree")):
            ax.bar(i + dx, v, 0.36, color=c, label=l if i == 0 else None)
    ax.legend(frameon=False, loc="upper left", handlelength=1, handleheight=1, borderaxespad=0)
    ax.set(xticks=[0, 1], xticklabels=["Commonwealth", "State"], ylim=(0, 1.3), xlim=(-0.5, 1.5), xlabel="Issuer", ylabel="Average profit (bp)")


def fig_b(ax) -> None:
    for i, (a, b) in enumerate(((c_agree["agree minus disagree"], chk.loc[("real", "passed minus failed"), A]), (c_stuck["moving minus stuck"], chk.loc[("working", "passed minus failed"), A]))):
        for dx, v, c, l in ((-0.19, a, S.PALE, "Commonwealth"), (0.19, b, S.DARK, "State")):
            ax.bar(i + dx, v, 0.36, color=c, label=l if i == 0 else None)
    ax.axhline(0, color="black", lw=0.5)
    ax.legend(frameon=False, loc="upper right", handlelength=1, handleheight=1, borderaxespad=0)
    ax.set(xticks=[0, 1], xticklabels=["Models agree", "Gap moving"], ylim=(-0.45, 1.1), xlim=(-0.5, 1.5), xlabel="Check", ylabel="Pass minus fail (bp)")


def fig_spread(ax) -> None:
    for s, c, ls in (("NSW", S.DARK, "-"), ("VIC", S.GREEN, "-"), ("QLD", S.PALE, "-"), ("NT", "black", ":")):
        ax.plot(spread.index, spread[s].interpolate(limit=6), color=c, ls=ls, lw=1, label=s)
    ax.legend(frameon=False, ncols=4, loc="lower center", bbox_to_anchor=(0.46, 1.0), handlelength=1.8, columnspacing=1.4, borderaxespad=0.2)
    ax.set(ylabel="Spread (bp)", ylim=(0, 115), xticks=pd.to_datetime([f"{y}-01-01" for y in range(2014, 2027, 3)]))
    ax.set_xticklabels([str(y) for y in range(2014, 2027, 3)])


def page() -> dict:
    cases, today = (json.loads((OUT / f"{f}.json").read_text()) for f in ("cases", "today"))
    sgn = lambda v: ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.1f}bp"
    lesson = ["The models disagreed. Two saw a cheap bond and two saw an expensive one, so there was nothing reliable to trade.",
              "The gap had pointed the same way for six months, so the third check said it was stuck. It closed anyway. This is why that check failed on state bonds.",
              "All four models agreed and the trade still lost. Bond markets were falling hard in late 2021, and the gap kept growing. Agreement improves the odds. It is not a guarantee.",
              "The models were right about the direction, but the gain was smaller than the cost of trading three bonds. This is the most common result."]
    game = []
    for c, l in zip(cases, lesson):
        cheap = c["side"] > 0
        game.append({"title": f"{c['bond']} bond looks {'cheap' if cheap else 'expensive'}", "sub": f"{c['date']}. The trade: {'buy' if cheap else 'sell'} it, hedged with the same state's bonds either side.",
                     "clues": [{"head": "Do four models agree?", "ok": c["real"], "type": "bars", "inline": 112, "unit": "", "rows": [{"l": MOD[m], "v": v} for m, v in c["gaps"].items()], "label": "Gap in basis points according to each model"},
                               {"head": "Is the gap big enough?", "ok": c["worth"], "type": "bars", "unit": "bp", "plus": False, "rows": [{"l": "Expected gain", "v": c["expected"]}, {"l": "Cost to trade", "v": c["cost"], "c": "old"}], "label": "Expected gain against cost"},
                               {"head": "Has the gap been moving?", "ok": c["working"], "type": "lines", "series": [{"y": c["history"], "c": "deep", "dot": True, "w": 2}], "refs": [{"v": 0, "l": "No gap", "solid": True}], "xt": [[0, "6 months ago"], [len(c["history"]) - 1, "Signal day"]], "label": "Average gap over the past six months"}],
                     "right": c["net"] > 0, "good": c["net"] > 0, "out": sgn(c["net"]), "outsub": f"after costs ({sgn(c['gross'])} before)", "lesson": l,
                     "path": {"y": c["path"], "refs": [{"v": 0, "solid": True}, {"v": c["cost"], "l": "Needed to cover costs"}], "xt": [[0, "Trade starts"], [len(c["path"]) - 1, "3 months later"]], "label": "Profit of the trade day by day"}})
    al, rp, rf = chk.loc[("all signals", "all")], chk.loc[("real", "passed")], chk.loc[("real", "failed")]
    q = spread[["NSW", "VIC", "QLD", "NT"]].interpolate(limit=6)
    yr = lambda y: next(i for i, d in enumerate(q.index) if d.year == y)
    line = lambda k, c, **o: {"y": [None if pd.isna(v) else round(v, 1) for v in q[k]], "c": c, **o}
    sig = [b for b in today["bonds"] if b["signal"]]
    items = [{"id": str(i), "f": b["state"], "x": b["years"], "y": b["gaps"]["sv"], "hot": b["signal"], "name": b["bond"],
              "text": f"Yield {b['yield']:.2f}%. " + (f"A signal: it looks {'cheap' if b['side'] > 0 else 'expensive'}." if b["signal"] else "Gap under 2bp, so not a signal."),
              "chart": {"type": "bars", "inline": 112, "rows": [{"l": MOD[m], "v": v} for m, v in b["gaps"].items()], "label": "Gap in basis points according to each model"},
              "kv": ([["All four models agree", "Yes" if b["real"] else "No", b["real"]], [f"Expected gain {b['expected']:.1f}bp, cost 2bp", "Enough" if b["worth"] else "Too small", b["worth"]],
                      [f"Same side for {b['same_way']}% of 6 months", "Moving" if b["working"] else "Stuck", b["working"]]] if b["signal"] else [["Years to maturity", f"{b['years']:.1f}"]])} for i, b in enumerate(today["bonds"])]
    nsw = [b for b in today["bonds"] if b["state"] == "NSW"]
    return {
        "hero": {"dots": [[b["years"], b["yield"], b["signal"]] for b in today["bonds"]], "r": 4, "label": "Yields of state bonds rising with maturity", "caption": f"Every state and territory bond by maturity and yield, {today['date']}. Green dots look mispriced."},
        "game": {"h2": "Would you make this trade?", "read": f"These four signals are real, taken from <mark>{clean['bonds']} bonds</mark> issued by Australia's states and territories. Read the clues, decide, then see what happened over the next three months. Gaps are in basis points: 1bp is 0.01% of yield.",
                 "ask": "Would you make the trade?", "yes": "Yes, trade it", "no": "No, leave it", "end": "These four were picked to show one lesson each. The averages below, across every signal, are the evidence.", "cases": game},
        "sections": [
            {"h2": "One check travelled. One didn’t.", "read": f"The rules were written for Commonwealth bonds and used here <mark>without changing anything</mark>. When all four models agreed, state bond trades earned <mark>{rp[A]:.2f}bp</mark>, against {rf[A]:.2f}bp when they didn’t. But the rule about stuck gaps added nothing.",
             "charts": [{"h3": "Do the models agree?", "sub": "Agreement helped in the first market, and helped even more in the second.", "type": "bars", "unit": "bp", "dec": 2, "label": "Profit when models agree and disagree",
                         "rows": [{"l": "State bonds, models agree", "v": rp[A], "c": "go", "t": f"{int(rp['trades']):,} trades"}, {"l": "State bonds, models disagree", "v": rf[A], "c": "go", "t": f"{int(rf['trades'])} trades"},
                                  {"l": "Commonwealth, models agree", "v": round(c_agree["models agree"], 2), "c": "old"}, {"l": "Commonwealth, models disagree", "v": round(c_agree["models disagree"], 2), "c": "old"}]},
                        {"h3": "Is it worth trading?", "sub": "Move the slider to set the gap between buying and selling prices.", "type": "bars", "unit": "bp", "dec": 2, "lo": -3, "hi": 1.2, "label": "Profit after costs",
                         "slider": {"min": 0, "max": 2, "step": 0.05, "value": 1, "times": 2, "dec": 2, "name": "Bid-ask spread in basis points", "text": "Spread <b>{v}bp</b>, so a round trip costs <b>{t}bp</b>"},
                         "rows": [{"l": "All signals", "v": al[A]}, {"l": "Models agree", "v": rp[A]}], "note": f"Break-even spread: {al[A] / 2:.2f}bp for all signals, {rp[A] / 2:.2f}bp when the models agree."},
                        {"h3": "Is the gap stuck?", "sub": "In state bonds, gaps that had been stuck for months earned just as much as gaps that had been moving.", "type": "bars", "unit": "bp", "dec": 2, "label": "Profit of moving and stuck gaps",
                         "rows": [{"l": "State bonds, moving", "v": chk.loc[("working", "passed"), A], "c": "go"}, {"l": "State bonds, stuck", "v": chk.loc[("working", "failed"), A], "c": "go"},
                                  {"l": "Commonwealth, moving", "v": round(c_stuck["still moving"], 2), "c": "old"}, {"l": "Commonwealth, stuck", "v": round(c_stuck["stuck"], 2), "c": "old"}]}]},
            {"h2": "It worked for every issuer", "read": f"Across <mark>{int(al['trades']):,} signals</mark> since 2013, trades made money before costs in all eight states and territories. In each one, trades did better when the models agreed.",
             "charts": [{"type": "cols", "unit": "bp", "dec": 1, "plus": False, "label": "Profit by state", "key": [["go", "Models agree"], ["old", "Models disagree"]],
                         "groups": [{"l": s, "v": [round(r["agree bp"], 2), round(r["disagree bp"], 2)], "t": [f"{int(r['trades'] - r['disagree trades'])} trades", f"{int(r['disagree trades'])} trades"]} for s, r in states.sort_values("trades", ascending=False).iterrows()],
                         "note": "Average profit per trade before costs, in basis points. Some bars rest on very few trades: hover to see how many."}]},
            {"h2": "Why each state needs its own curve", "read": f"Investors ask every state for more than they ask the Commonwealth, and the extra amount keeps changing. On {today['date']} it was <mark>{spread['NSW'].iloc[-1]:.0f}bp</mark> for New South Wales and <mark>{spread['VIC'].iloc[-1]:.0f}bp</mark> for Victoria at ten years.",
             "charts": [{"type": "lines", "h": 320, "ticks": [0, 50, 100], "unit": "bp", "left": 60, "lo": 0, "hi": 118, "key": [["old", "NT"], ["lit", "QLD"], ["go", "VIC"], ["deep", "NSW"]], "series": [line("NT", "old"), line("QLD", "lit"), line("VIC", "go"), line("NSW", "deep")],
                         "xt": [[0, "2013"], [yr(2017), "2017"], [yr(2021), "2021"], [len(q) - 1, "2026"]], "label": "Ten-year yield above the Commonwealth, by state", "note": "Ten-year yield above the Commonwealth, in basis points."}]},
            {"h2": f"On {today['date']}, {len(sig)} of {len(today['bonds'])} bonds looked mispriced", "read": f"All four models agreed on {sum(b['real'] for b in sig)} of them. Choose a state, then select a bond. Above the line looks cheap, below looks expensive. Green dots are signals.",
             "explore": {"filters": [s for s in ("NSW", "VIC", "QLD", "WA", "SA", "TAS", "NT", "ACT") if any(b["state"] == s for b in today["bonds"])], "start": "NSW", "items": items, "yt": [-10, -5, 0, 5, 10], "y0": -13, "y1": 13, "band": [-2, 2], "xt": [5, 10, 15, 20, 25],
                         "x0": 0, "xlab": "Years until the bond matures", "top": "Cheap", "bottom": "Expensive", "label": "Gap of each bond by maturity"}}],
        "foot": ["Olivia Zhen, Bachelor of Advanced Computing and Commerce, University of Sydney.", "Independent student research. Not affiliated with or endorsed by any company or the Reserve Bank of Australia. Not investment advice.",
                 "Source: Reserve Bank of Australia 2026, tables F16 and F16.1. Gaps, trades and checks are the author's own calculations."]}


if __name__ == "__main__":
    S.figures(fig_a, fig_b, fig_spread)
    S.build("Can you trust a cheap state bond?", "Three checks were written for Commonwealth bonds. Do they still work in a market they have never seen?", page(), numbers(),
            {"fig:case": r"\section{Method}", "fig:results": r"\subsection{Number of Checks Passed}"},
            {"fig_results_a": "Profit is higher when models agree, in both markets", "fig_results_b": "Agreement helps in both markets, the persistence check only in the first", "fig_case": "Ten-year spreads of four issuers over the Commonwealth"})
