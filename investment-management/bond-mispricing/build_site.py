"""
Build the paper and the interactive page from the pipeline's outputs.

Every number in both comes from outputs/, so nothing is typed by hand.
    report/report.pdf   the paper
    docs/index.html     the page (works on its own, no server needed), with docs/report.pdf beside it

Run after the pipeline:  python build_site.py      (needs LaTeX with the acmart class, and pandoc)
"""

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
from PIL import Image

import paper_figures

NAMES = {"as written": "Main specification", "signal 1.5bp": r"Threshold 1.5\,bp", "signal 3bp": r"Threshold 3\,bp", "Nelson-Siegel signal": "Nelson--Siegel signals",
         "spline signal": "Spline signals", "neighbours signal": "Neighbour signals", "stuck at 80%": "Stuck above 80%", "stuck at 100%": "Stuck at 100%",
         "without 2020-21": "Excluding 2020--2021", "held 21 days": "Held 21 days", "held 126 days": "Held 126 days"}
OUT, DOCS, REP = Path("outputs"), Path("docs"), Path("report")


def numbers() -> tuple[dict, dict]:
    cost = pd.read_csv(OUT / "costs_periods.csv", index_col="period")
    agree = pd.read_csv(OUT / "real_agreement.csv").set_index(["period", "group"])
    stuck = pd.read_csv(OUT / "fading_stuck.csv").set_index(["period", "group"])
    score = pd.read_csv(OUT / "trust_score.csv").set_index(["period", "checks passed"])
    fc = pd.read_csv(OUT / "trust_forecast.csv", index_col="model")
    rob = pd.read_csv(OUT / "trust_robust.csv")
    path = pd.read_csv(OUT / "fading_path.csv", index_col="days")
    half = pd.read_csv(OUT / "fading_halflife.csv", index_col="period")["days"]
    delay = pd.read_csv(OUT / "real_delay.csv").set_index(["period", "days held", "start"])
    worth = pd.read_csv(OUT / "costs_check.csv").set_index(["period", "group"])
    cases = json.loads((OUT / "cases.json").read_text())
    today = json.loads((OUT / "today.json").read_text())
    y = pd.read_csv("data_clean/yields.csv", index_col="date")

    a, S = "average bp", lambda p, k, c="average bp": score.loc[(p, k), c]
    f2, i0 = lambda v: f"{v:.2f}", lambda v: f"{int(round(v)):,}"
    n = {"nbonds": y.shape[1], "ndays": f"{len(y):,}", "nspikes": json.loads((OUT / "cleaning.json").read_text())["errors_blanked"],
         "t_all": f"{cost.loc['test', 't']:.1f}", "g_all": f2(cost.loc["test", a]), "g_hi": f2(S("test", "2 or 3")),
         "t_diff": f"{S('test', '2 or 3 minus 0 or 1', 't'):.1f}", "diff": f2(S("test", "2 or 3 minus 0 or 1")),
         "g_lo": f2(rob.loc[0, "0 or 1 passed bp"]), "be_hi": f2(S("test", "2 or 3") / 2), "be_all": f2(cost.loc["test", a] / 2),
         "n_d": i0(cost.loc["design", "trades"]), "n_t": i0(cost.loc["test", "trades"]), "g_d": f2(cost.loc["design", a]),
         "w_d": i0(cost.loc["design", "won %"]), "w_t": i0(cost.loc["test", "won %"]), "t_d": f"{cost.loc['design', 't']:.1f}",
         "net_d": f"${f2(cost.loc['design', 'after medium cost'])}$", "net_t": f"${f2(cost.loc['test', 'after medium cost'])}$",
         "fall": i0(100 * (1 - cost.loc["test", a] / cost.loc["design", a])), "same_t": f2(delay.loc[("test", 63, "signal day"), a]),
         "dis_d": i0(agree.loc[("design", "models disagree"), "share %"]), "dis_t": i0(agree.loc[("test", "models disagree"), "share %"]),
         "ag": f2(agree.loc[("test", "agree minus disagree"), a]), "ag_t": f"{agree.loc[('test', 'agree minus disagree'), 't']:.1f}",
         "st": f2(stuck.loc[("test", "moving minus stuck"), a]), "st_t": f"{stuck.loc[('test', 'moving minus stuck'), 't']:.1f}",
         "half": i0(half["design"]), "open": i0(path["test"].iloc[-1]), "hi_n": i0(S("test", "2 or 3", "trades")),
         "fe": i0(-fc.loc["size + three checks", "error vs size of gap %"]), "t_const": f"{fc.loc['size + three checks', 't (better than average only)']:.1f}",
         "apr": i0(abs(next(c["gross"] for c in cases if c["id"] == "TB137")))}
    for k, (tab, yes, no) in {"c1": (agree, "models agree", "models disagree"), "c2": (worth, "worth trading", "not worth trading"),
                              "c3": (stuck, "still moving", "stuck")}.items():
        for q, p in (("d", "design"), ("t", "test")):
            for r, g in (("p", yes), ("f", no)):
                n[f"{k}{q}{r}"], n[f"{k}{q}{r}n"] = f2(tab.loc[(p, g), a]), i0(tab.loc[(p, g), "trades"])
    for k in "0123":
        for q, p in (("d", "design"), ("t", "test")):
            n[f"s{k}{q}"], n[f"s{k}{q}n"] = f"${f2(S(p, k))}$", i0(S(p, k, "trades"))
        n[f"s{k}c"] = f"${f2(S('test', k, 'after medium cost'))}$"
    n["robust"] = "\n".join(f"{NAMES.get(r['choice'], r['choice'])} & {f2(r['all signals bp'])} & {f2(r['0 or 1 passed bp'])} & "
                            f"{f2(r['2 or 3 passed bp'])} \\\\" for _, r in rob.iterrows()).replace("%", r"\%")

    lessons = {
        "TB155": "The models disagreed. Two curves said expensive, while the other two methods saw almost nothing. The gap came from the curve's shape, not the bond.",
        "TB137": "All four models agreed and it still went badly wrong. The Reserve Bank was buying this bond to hold down three-year yields. The clearest clue was the third check: in six months, the gap had never once changed direction.",
        "TB141": f"This one passed everything. It is one of only {i0(S('test', '3', 'trades'))} signals since 2013 that did.",
        "TB146": "The models were right about the direction, but the gain was too small to cover the cost of trading three bonds."}
    for c in cases:
        c["lesson"] = lessons[c["id"]]
    sig = [b for b in today["bonds"] if b["signal"]]
    word = lambda k: {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(k, str(k))
    passes = [sum((b["real"], b["worth"], b["working"])) for b in sig]
    head = f"On {today['date']}, {word(len(sig))} of {len(today['bonds'])} bonds looked mispriced"
    head += "" if not sig else (", and it failed every check" if passes == [0] else f", passing {passes[0]} of 3 checks" if len(sig) == 1 else "")
    page = {
        "threeread": f"We tested <mark>{n['n_t']} signals</mark> since 2013. They made money {n['w_t']}% of the time and pass a strict statistical test. But the average profit was only <mark>{cost.loc['test', a]:.1f}bp</mark> a trade, while buying and selling costs about <mark>2bp</mark>.",
        "scoreread": f"The checks were written down using trades up to June 2012, then tested once on later years. Trades passing two or three earned <mark>{n['g_hi']}bp</mark>, against {n['g_lo']}bp for the rest. That is still less than the cost, and only {i0(S('test', '3', 'trades'))} trades passed all three.",
        "todayread": "Each dot is a bond. Above the line looks cheap, below looks expensive. Only dots outside the shaded band count as signals. Select any bond to see what each model says.",
        "cases": cases,
        "real": {q: [round(agree.loc[(q, g), a], 2) for g in ("models agree", "models disagree")] for q in ("design", "test")}
                | {k: [i0(agree.loc[(q, g), "trades"]) for g in ("models agree", "models disagree")] for k, q in (("nd", "design"), ("nt", "test"))},
        "cost": {"all": cost.loc["test", a], "high": S("test", "2 or 3")},
        "path": {"days": path.index.tolist(), "design": path["design"].tolist(), "test": path["test"].tolist()},
        "score": [{"l": l, "d": S("design", k), "t": S("test", k), "nd": i0(S("design", k, "trades")), "nt": i0(S("test", k, "trades"))}
                  for l, k in (("No checks passed", "0"), ("One", "1"), ("Two or three", "2 or 3"))],
        "today": today, "todayhead": head}
    return n, page


def build_paper(n: dict) -> str:
    """Fill in the numbers, make report.pdf, and return a plain-text-flow version of the paper for phones and screen readers."""
    paper_figures.main()
    tex = re.sub(r"@@(\w+)@@", lambda m: str(n[m[1]]), (REP / "template.tex").read_text())
    (REP / "report.tex").write_text(tex)
    r = subprocess.run(["latexmk", "-pdf", "-g", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=REP, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout[-2500:])
    for ext in ("aux", "bbl", "blg", "fdb_latexmk", "fls", "log", "out"):
        (REP / f"report.{ext}").unlink(missing_ok=True)
    for f in ("fig_results_a", "fig_results_b", "fig_case"):
        subprocess.run(["pdftocairo", "-png", "-r", "220", "-singlefile", f"{f}.pdf", f], cwd=REP, check=True)

    # pandoc doesn't know the ACM class, so give it a plain article with the same words
    plain = tex.replace(r"\documentclass[sigconf,nonacm,screen]{acmart}", r"\documentclass{article}").replace("figure*", "figure")
    plain = re.sub(r"\\(captionsetup|settopmatter|graphicspath)\{.*\}\n", "", plain)
    plain = re.sub(r"\\affiliation\{.*?\\country\{Australia\}\}", "", plain, flags=re.S)
    bib = (REP / "references.bib").read_text()
    def names(key: str) -> str:                                  # "Hu et al.", as LaTeX prints it
        who = re.search(rf"\{{{key}, author=\{{(.*?)\}}, title", bib)[1].split(" and ")
        last = [w.split(",")[0] for w in who]
        return last[0] + (" et al." if len(last) > 2 else f" and {last[1]}" if len(last) == 2 else "")
    plain = re.sub(r"\\citet\{(\w+)\}", lambda m: names(m[1]) + r"~\cite{" + m[1] + "}", plain)
    plain = re.sub(r"\\cmidrule(\(\w+\))?\{[\d-]+\}", "", plain)
    for name, before in (("fig:results", r"\subsection{Combined Checks}"), ("fig:case", "The conclusion depends on")):
        block = next(b for b in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", plain, re.S) if name in b)      # one column: place it by its text
        plain = plain.replace(block, "").replace(before, block + "\n\n" + before, 1)
    words = re.search(r"\\keywords\{(.*?)\}", plain)[1]
    plain = re.sub(r"\\(keywords|Description)\{.*?\}\n", "", plain).replace("fig_results.pdf", "fig_results.png").replace("fig_case.pdf", "fig_case.png")
    # double braces stop pandoc from putting the titles into lower case
    web = re.sub(r"\btitle=\{(.*?)\}, (?=\w+=)", r"title={{\1}}, ", bib)
    web = re.sub(r"institution=\{(.*?)\}, type=\{(.*?)\}(?:, number=\{(.*?)\})?", lambda m: f"institution={{{m[2]}{' ' + m[3] if m[3] else ''}, {m[1]}}}", web)
    (REP / "web.bib").write_text(web.replace("@misc", "@article").replace("howpublished=", "journal="))
    html = subprocess.run(["pandoc", "-f", "latex", "-t", "html", "--mathml", "--number-sections", "--standalone", "--citeproc", "--csl=acm.csl",
                           "--bibliography=web.bib", "--metadata", "lang=en", "--metadata", "reference-section-title=References",
                           "--metadata", "link-citations=true"],
                          cwd=REP, input=plain, capture_output=True, text=True, check=True).stdout
    (REP / "web.bib").unlink()
    body = re.search(r"<body>(.*)</body>", html, re.S)[1]

    count = iter(range(1, 99))                                   # number equations, tables and figures as LaTeX does
    body = re.sub(r'(<math display="block".*?</math>)', lambda m: f'<span class="eq">{m[1]}<span>({next(count)})</span></span>', body, flags=re.S)
    tabs, figs = iter(range(1, 99)), iter(range(1, 99))
    body = re.sub(r"<caption>", lambda m: f"<caption>Table {next(tabs)}: ", body)
    body = re.sub(r"<figcaption[^>]*>(?:<p>)?", lambda m: f"<figcaption>Figure {next(figs)}: ", body)
    body = re.sub(r"(<table.*?</table>)", r'<div class="tw">\1</div>', body, flags=re.S)
    pic = lambda f, alt: f'<img src="{data_uri(REP / f)}" alt="{alt}">'
    body = re.sub(r'<img src="fig_results\.png"[^>]*>', lambda m: '<span class="pair">' + pic("fig_results_a.png", "Gaps close more slowly after 2013")
                  + pic("fig_results_b.png", "Profit rises with the number of checks passed") + "</span>", body)
    body = re.sub(r'<img src="fig_case\.png"[^>]*>', lambda m: '<span class="one">' + pic("fig_case.png", "Gap of the April 2024 bond under four models") + "</span>", body)
    body = re.sub(r'(<p class="author">.*?</p>)', r'\1<p class="author">University of Sydney, Sydney, Australia</p>', body, flags=re.S)
    body = body.replace("</header>", f'</header><p class="keys"><i>Keywords:</i> {words}</p>', 1)
    return re.sub(r"<(/?)h([12])", lambda m: f"<{m[1]}h{int(m[2]) + 2}", body)      # keep one h1 on the page


def data_uri(f: Path, kind: str = "image/png") -> str:
    return f"data:{kind};base64,{base64.b64encode(f.read_bytes()).decode()}"


def page_images() -> str:
    """The paper's pages as pictures, so the page shows exactly what the PDF shows."""
    tmp = REP / "pages"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    subprocess.run(["pdftoppm", "-r", "170", "-gray", "-png", "report.pdf", "pages/p"], cwd=REP, check=True)
    for f in tmp.glob("*.png"):                                 # sixteen greys are plenty for text, and load fast
        Image.open(f).quantize(16).save(f, optimize=True)
    out = "".join(f'<img src="{data_uri(f)}" alt="" loading="lazy" width="1445" height="1870">' for f in sorted(tmp.glob("*.png")))
    shutil.rmtree(tmp)
    return out


def main() -> None:
    n, page = numbers()
    paper = build_paper(n)
    fonts = "".join(f"@font-face{{font-family:Lato;font-weight:{w};font-display:swap;src:url(data:font/woff2;base64,"
                    f"{base64.b64encode(Path(f'site/fonts/lato-latin-{w}-normal.woff2').read_bytes()).decode()}) format('woff2')}}\n" for w in (300, 400, 700))
    fonts += "".join(f"@font-face{{font-family:Libertinus;font-weight:{w};font-style:{st};font-display:swap;src:url({data_uri(Path(f'site/fonts/{f}.woff2'), 'font/woff2')}) format('woff2')}}\n"
                     for f, w, st in (("libertinus-regular", 400, "normal"), ("libertinus-italic", 400, "italic"), ("libertinus-semibold", 600, "normal")))
    html = Path("site/template.html").read_text()
    for key, val in (("__FONTS__", fonts), ("__PAGES__", page_images()), ("__PAPER__", paper), ("__DATA__", json.dumps(page, separators=(",", ":"), allow_nan=False))):
        assert html.count(key) == 1
        html = html.replace(key, val)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html)
    shutil.copy(REP / "report.pdf", DOCS / "report.pdf")
    print(f"Wrote docs/index.html ({len(html) / 1024:.0f} KB) and docs/report.pdf")


if __name__ == "__main__":
    main()
