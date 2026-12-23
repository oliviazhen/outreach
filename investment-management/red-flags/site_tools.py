"""
Turns a project's numbers into its two outputs. Used by build_site.py.

    report/report.pdf   the paper, from report/template.tex (every @@name@@ is replaced by a number)
    docs/index.html     the page (works on its own, no server needed), with docs/report.pdf beside it
"""

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from PIL import Image

DOCS, REP, SITE = Path("docs"), Path("report"), Path("site")
FONT = REP / "fonts" / "LibertinusSerif-Regular.otf"          # the typeface the ACM template uses
fm.fontManager.addfont(FONT)
STYLE = {"pdf.fonttype": 3, "mathtext.fontset": "stix", "font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 8.5, "axes.linewidth": 0.5,
         "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5}
DARK, GREEN, PALE = "#20394a", "#1f8a5b", "#9db0b9"


def figures(panel_a, panel_b, single) -> None:
    """Figure 1: two panels across both columns (and each on its own, for the web page). Figure 2: one column."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.95), gridspec_kw={"wspace": 0.26})
        for ax, draw, letter in zip(axes, (panel_a, panel_b), "ab"):
            draw(ax)
            ax.set_xlabel(f"({letter}) {ax.get_xlabel()}")
        fig.savefig(REP / "fig_results.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        for draw, name, letter in ((panel_a, "fig_results_a", "(a) "), (panel_b, "fig_results_b", "(b) "), (single, "fig_case", "")):
            fig, ax = plt.subplots(figsize=(3.35, 2.15) if name == "fig_case" else (3.4, 2.3))
            draw(ax)
            ax.set_xlabel(letter + ax.get_xlabel())
            fig.savefig(REP / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)


def data_uri(f: Path, kind: str = "image/png") -> str:
    return f"data:{kind};base64,{base64.b64encode(f.read_bytes()).decode()}"


def build_paper(n: dict, place: dict, alt: dict) -> str:
    """Fill in the numbers, make report.pdf, and return the same paper as flowing text for phones and screen readers."""
    tex = re.sub(r"@@(\w+)@@", lambda m: str(n[m[1]]), (REP / "template.tex").read_text())
    (REP / "report.tex").write_text(tex)
    r = subprocess.run(["latexmk", "-pdf", "-g", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=REP, capture_output=True, text=True)
    log = (REP / "report.log").read_text(errors="replace")
    if r.returncode or "undefined citations" in log or "undefined references" in log:
        raise SystemExit(r.stdout[-2500:])
    for ext in ("aux", "bbl", "blg", "fdb_latexmk", "fls", "log", "out"):
        (REP / f"report.{ext}").unlink(missing_ok=True)
    for f in ("fig_results_a", "fig_results_b", "fig_case"):
        subprocess.run(["pdftocairo", "-png", "-r", "220", "-singlefile", f"{f}.pdf", f], cwd=REP, check=True)

    # pandoc doesn't know the ACM class, so give it a plain article with the same words
    plain = tex.replace(r"\documentclass[sigconf,nonacm,screen]{acmart}", r"\documentclass{article}").replace("figure*", "figure")
    plain = re.sub(r"\\(captionsetup|settopmatter|graphicspath)(\[\w+\])?\{.*\}\n", "", plain)
    plain = re.sub(r"\\affiliation\{.*?\\country\{Australia\}\}", "", plain, flags=re.S)
    bib = (REP / "references.bib").read_text()
    def names(key: str) -> str:                                  # "Hu et al.", as LaTeX prints it
        who = re.search(rf"\{{{key}, author=\{{(.*?)\}}, title", bib)[1].replace("{", "").replace("}", "").split(" and ")
        last = [w.split(",")[0] for w in who]
        return last[0] + (" et al." if len(last) > 2 else f" and {last[1]}" if len(last) == 2 else "")
    plain = re.sub(r"\\citet\{(\w+)\}", lambda m: names(m[1]) + r"~\cite{" + m[1] + "}", plain)
    plain = re.sub(r"\\cmidrule(\(\w+\))?\{[\d-]+\}", "", plain)
    for name, before in place.items():                           # one column: put each figure by the text that discusses it
        block = next(b for b in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", plain, re.S) if name in b)
        plain = plain.replace(block, "")
        assert before in plain, before
        plain = plain.replace(before, block + "\n\n" + before, 1)
    words = re.search(r"\\keywords\{(.*?)\}", plain)[1]
    plain = re.sub(r"\\(keywords|Description)\{.*?\}\n", "", plain).replace("fig_results.pdf", "fig_results.png").replace("fig_case.pdf", "fig_case.png")
    # double braces stop pandoc from putting the titles into lower case
    web = re.sub(r"\btitle=\{(.*?)\}, (?=\w+=)", r"title={{\1}}, ", bib)
    web = re.sub(r"institution=\{(.*?)\}, type=\{(.*?)\}(?:, number=\{(.*?)\})?", lambda m: f"institution={{{m[2]}{' ' + m[3] if m[3] else ''}, {m[1]}}}", web)
    (REP / "web.bib").write_text(web.replace("@misc", "@article").replace("howpublished=", "journal="))
    html = subprocess.run(["pandoc", "-f", "latex", "-t", "html", "--mathml", "--number-sections", "--standalone", "--citeproc", "--csl=acm.csl", "--bibliography=web.bib",
                           "--metadata", "lang=en", "--metadata", "reference-section-title=References", "--metadata", "link-citations=true"],
                          cwd=REP, input=plain, capture_output=True, text=True, check=True).stdout
    (REP / "web.bib").unlink()
    body = re.search(r"<body>(.*)</body>", html, re.S)[1]

    count = iter(range(1, 99))                                   # number equations, tables and figures as LaTeX does
    body = re.sub(r'(<math display="block".*?</math>)', lambda m: f'<span class="eq">{m[1]}<span>({next(count)})</span></span>', body, flags=re.S)
    tabs, figs = iter(range(1, 99)), iter(range(1, 99))
    body = re.sub(r"<caption>", lambda m: f"<caption>Table {next(tabs)}: ", body)
    body = re.sub(r"<figcaption[^>]*>(?:<p>)?", lambda m: f"<figcaption>Figure {next(figs)}: ", body)
    body = re.sub(r"(<table.*?</table>)", r'<div class="tw">\1</div>', body, flags=re.S)
    pic = lambda f: f'<img src="{data_uri(REP / f"{f}.png")}" alt="{alt[f]}">'
    body = re.sub(r'<img src="fig_results\.png"[^>]*>', lambda m: '<span class="pair">' + pic("fig_results_a") + pic("fig_results_b") + "</span>", body)
    body = re.sub(r'<img src="fig_case\.png"[^>]*>', lambda m: '<span class="one">' + pic("fig_case") + "</span>", body)
    body = re.sub(r'(<p class="author">.*?</p>)', r'\1<p class="author">University of Sydney, Sydney, Australia</p>', body, flags=re.S)
    body = body.replace("</header>", f'</header><p class="keys"><i>Keywords:</i> {words}</p>', 1)
    return re.sub(r"<(/?)h([12])", lambda m: f"<{m[1]}h{int(m[2]) + 2}", body)      # keep one h1 on the page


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


def build(title: str, lede: str, page: dict, numbers: dict, place: dict, alt: dict) -> None:
    paper = build_paper(numbers, place, alt)
    face = lambda fam, f, w, st="normal": f"@font-face{{font-family:{fam};font-weight:{w};font-style:{st};font-display:swap;src:url({data_uri(SITE / 'fonts' / f'{f}.woff2', 'font/woff2')}) format('woff2')}}\n"
    fonts = "".join(face("Lato", f"lato-latin-{w}-normal", w) for w in (300, 400, 700)) + face("Libertinus", "libertinus-regular", 400) + face("Libertinus", "libertinus-italic", 400, "italic") + face("Libertinus", "libertinus-semibold", 600)
    html = (SITE / "template.html").read_text().replace("__TITLE__", title).replace("__LEDE__", lede)
    for key, val in (("__FONTS__", fonts), ("__PAGES__", page_images()), ("__PAPER__", paper), ("__DATA__", json.dumps(page, separators=(",", ":"), allow_nan=False)), ("__SCRIPT__", (SITE / "page.js").read_text())):
        assert html.count(key) == 1, key
        html = html.replace(key, val)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html)
    shutil.copy(REP / "report.pdf", DOCS / "report.pdf")
    print(f"Wrote docs/index.html ({len(html) / 1024:.0f} KB) and docs/report.pdf")
