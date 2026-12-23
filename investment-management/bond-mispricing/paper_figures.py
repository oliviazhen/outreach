"""The two figures in the paper, drawn from the pipeline's outputs. Called by build_site.py."""

from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd

OUT, REP = Path("outputs"), Path("report")
FONT = REP / "fonts" / "LibertinusSerif-Regular.otf"          # the typeface the ACM template uses
fm.fontManager.addfont(FONT)
STYLE = {"pdf.fonttype": 3, "mathtext.fontset": "stix",
         "font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 8.5, "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5}
DARK, GREEN, PALE = "#20394a", "#1f8a5b", "#9db0b9"


def panel_gap(ax) -> None:
    path = pd.read_csv(OUT / "fading_path.csv", index_col="days")
    ax.plot(path.index, path["design"], color=PALE, lw=1.4, ls="--")
    ax.plot(path.index, path["test"], color=DARK, lw=1.4)
    ax.text(124, path["test"].iloc[-1] + 13, "2013–2026", ha="right", color=DARK)
    ax.text(124, path["design"].iloc[-1] - 13, "1992–2012", ha="right", color="#5f7480")
    ax.set(ylim=(0, 104), xlim=(0, 128), xticks=[0, 21, 42, 63, 84, 105, 126], xlabel="Trading days held", ylabel="Gap remaining (%)")


def panel_score(ax) -> None:
    score = pd.read_csv(OUT / "trust_score.csv").set_index(["period", "checks passed"])["average bp"]
    keys = ["0", "1", "2 or 3"]
    for shift, p, c, label in ((-0.19, "design", PALE, "1992–2012"), (0.19, "test", DARK, "2013–2026")):
        ax.bar([i + shift for i in range(3)], [score[p, k] for k in keys], 0.36, color=c, label=label)
    ax.axhline(0, color="black", lw=0.5)
    ax.axhline(2, color="black", lw=0.6, ls=(0, (4, 3)))
    ax.text(-0.42, 2.06, "Assumed cost", va="bottom")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.8), handlelength=1, handleheight=1, borderaxespad=0)
    ax.set(xticks=range(3), xticklabels=["0", "1", "2–3"], ylim=(-0.3, 2.5), xlim=(-0.5, 2.5), xlabel="Checks passed", ylabel="Average profit (bp)")


def results() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.95), gridspec_kw={"wspace": 0.24})
    for ax, draw, letter in zip(axes, (panel_gap, panel_score), "ab"):
        draw(ax)
        ax.set_xlabel(f"({letter}) {ax.get_xlabel()}")
    fig.savefig(REP / "fig_results.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    for draw, letter in ((panel_gap, "a"), (panel_score, "b")):      # the same panels, one file each, for the web page
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        draw(ax)
        ax.set_xlabel(f"({letter}) {ax.get_xlabel()}")
        fig.savefig(REP / f"fig_results_{letter}.pdf", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def case() -> None:
    names = {"ns": ("Nelson–Siegel", "-", PALE), "sv": ("Svensson", "-", DARK), "spline": ("Spline", "--", GREEN), "near": ("Neighbours", ":", "black")}
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    for m, (label, ls, c) in names.items():
        g = pd.read_csv(f"data_clean/gap_{m}.csv", index_col="date", parse_dates=True)["TB137"].loc["2020-01":"2022-09"]
        ax.plot(g.index, g.rolling(5, center=True, min_periods=1).mean(), ls=ls, lw=1, color=c, label=label)
    ax.axhline(0, color="black", lw=0.5)
    for d in ("2020-11-30", "2021-11-02"):
        ax.axvline(pd.Timestamp(d), color="black", lw=0.6, ls=(0, (1, 2)))
    ax.set(ylabel="Gap (bp)", xticks=pd.to_datetime(["2020-01-01", "2020-07-01", "2021-01-01", "2021-07-01", "2022-01-01", "2022-07-01"]))
    ax.set_xticklabels(["Jan 2020", "Jul", "Jan 2021", "Jul", "Jan 2022", "Jul"])
    ax.legend(frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.46, 1.0), handlelength=2, columnspacing=1.6, borderaxespad=0.2, labelspacing=0.25)
    fig.savefig(REP / "fig_case.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    with plt.rc_context(STYLE):
        results()
        case()


if __name__ == "__main__":
    main()
