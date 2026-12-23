"""Stage 6: charts for the README, styled to match the Shift SME Index website"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

from . import config as C
from .stage3_sampling import published_se

# Shift's palette, taken from the SME Index pages
TEAL, NAVY, INK, INK2 = "#00b7c1", "#1b3642", "#324a55", "#5b6f78"
GREY, LIGHT_BLUE, PANEL, GRID, TICK = "#708189", "#cfe9f3", "#f4f9f9", "#e2ddd5", "#839298"
SOURCE = "Source: Shift SME Economy Index, Nov 2026 release. Independent analysis, not endorsed by Shift"

# Poppins is the open font Shift's charts use, fall back quietly if it's missing
for f in (C.ROOT / "assets" / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": ["Poppins", "DejaVu Sans"], "axes.edgecolor": GRID,
                     "xtick.color": TICK, "ytick.color": TICK, "xtick.labelsize": 9, "ytick.labelsize": 9})


def _frame(fig, ax, title, subtitle):
    # Title block and source line sit on the figure, the plot sits on a light panel
    # Positions in inches so short and tall charts get the same spacing
    h = fig.get_figheight()
    fig.text(0.04, 1 - 0.3 / h, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.04, 1 - 0.68 / h, subtitle, fontsize=10, color=INK2, va="top")
    fig.text(0.04, 0.18 / h, SOURCE, fontsize=7.5, color=TICK)
    ax.set_facecolor(PANEL)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)


def _save(fig, name):
    fig.savefig(C.OUT / name, dpi=200, facecolor="white")
    plt.close(fig)


def chart_signal():
    raw = pd.read_csv(C.PROCESSED / "index_panel.csv", index_col=0, parse_dates=True)["national"]
    adj = pd.read_csv(C.PROCESSED / "index_calendar_adjusted.csv", index_col=0, parse_dates=True)["national"]
    # Same 95% sampling band as the interactive page
    ci = raw.apply(lambda v: 1.96 * published_se(v, C.N_NATIONAL)["se_level"])
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.78, bottom=0.12)
    _frame(fig, ax, "Published and calendar-adjusted Index",
           "National, monthly, Jun 2021 to Nov 2026. Band: 95% sampling error around the adjusted reading")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.fill_between(adj.index, adj - ci, adj + ci, color=TEAL, alpha=0.18, lw=0, label="Sampling error band")
    ax.plot(raw.index, raw, color=GREY, lw=1.4, label="Published")
    ax.plot(adj.index, adj, color=TEAL, lw=2.4, label="Calendar-adjusted")
    ax.axhline(50, color=NAVY, lw=1, ls=(0, (4, 4)))
    ax.text(adj.index[0], 50.12, "50 = neutral", color=NAVY, fontsize=8.5, ha="left", va="bottom",
            bbox=dict(facecolor=PANEL, edgecolor="none", pad=1.5), zorder=5)
    ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    _save(fig, "fig1_national_signal.png")


def chart_decomposition(summary):
    d = summary["4_trend"]["noise_decomposition"]
    parts = [("Calendar (weekday mix)", d["share_calendar"], TEAL),
             ("Everything else, incl. real change", d["share_other"], LIGHT_BLUE),
             ("Sampling error (assumed sample)", d["share_sampling"], NAVY)]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    fig.subplots_adjust(left=0.04, right=0.96, top=0.6, bottom=0.46)
    _frame(fig, ax, "The calendar drives most monthly moves",
           "Share of the variance in the national Index's monthly changes")
    ax.set_facecolor("white")
    left = 0
    for label, share, colour in parts:
        ax.barh(0, share, left=left, color=colour, height=0.6, edgecolor="white", linewidth=2)
        left += share
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([])
    # Key under the bar, one entry per part (shares round half up, like the web page)
    for i, (label, share, colour) in enumerate(parts):
        x = 0.04 + i * 0.31
        fig.patches.append(plt.Rectangle((x, 0.3), 0.012, 0.045, color=colour, transform=fig.transFigure))
        fig.text(x + 0.02, 0.322, label, fontsize=9, color=INK, va="center")
        fig.text(x + 0.02, 0.235, f"{int(share * 100 + 0.5)}%", fontsize=11, fontweight="bold", color=NAVY, va="center")
    _save(fig, "fig2_noise_decomposition.png")


def chart_segments():
    raw = pd.read_csv(C.PROCESSED / "index_panel.csv", index_col=0, parse_dates=True)
    adj = pd.read_csv(C.PROCESSED / "index_calendar_adjusted.csv", index_col=0, parse_dates=True)
    names = {"national": "National", "small": "Small", "established": "Established", "corporate": "Corporate",
             "nsw": "NSW", "vic": "VIC", "qld": "QLD", "wa": "WA", "sa": "SA",
             "construction": "Construction", "retail": "Retail", "accommodation_food": "Accommodation & food",
             "rental_real_estate": "Rental & real estate", "transport": "Transport & warehousing",
             "manufacturing": "Manufacturing", "professional": "Professional services"}
    cols = list(names)[::-1]
    pub, cal = raw[cols].diff().iloc[-1], adj[cols].diff().iloc[-1]
    fig, ax = plt.subplots(figsize=(10, 7.4))
    fig.subplots_adjust(left=0.25, right=0.96, top=0.86, bottom=0.07)
    _frame(fig, ax, "Every segment, latest month",
           "Change in November 2026 in Index points, published (grey) and with the calendar effect removed (teal)")
    y = range(len(cols))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.axvline(0, color=NAVY, lw=1)
    ax.hlines(y, pub, cal, color="#9ea8ae", lw=1.5)
    ax.scatter(pub, y, s=46, color="#9ea8ae", zorder=3)
    ax.scatter(cal, y, s=60, color=TEAL, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels([names[c] for c in cols], color=INK, fontsize=9.5)
    _save(fig, "fig3_segments_latest.png")


def chart_abs(summary):
    s = summary["5_abs"]
    rows = [("Jun 2021 to Sep 2026", "full"), ("2023 onwards", "post_covid")]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    fig.subplots_adjust(left=0.22, right=0.94, top=0.66, bottom=0.2)
    _frame(fig, ax, "Removing the calendar tightens the link to ABS spending",
           "Same-month correlation with ABS discretionary household spending, published (grey) and adjusted (teal)")
    ax.set_facecolor("white")
    for i, (label, key) in enumerate(rows[::-1]):
        pub = s[f"hsi_discretionary|{key}|published"]["corr_lag0"]
        cal = s[f"hsi_discretionary|{key}|calendar_adjusted"]["corr_lag0"]
        ax.plot([0, 1], [i, i], color="#eef1f2", lw=8, solid_capstyle="round", zorder=1)
        ax.plot([pub, cal], [i, i], color="#9ea8ae", lw=2, zorder=2)
        ax.scatter([pub], [i], s=110, color="#9ea8ae", zorder=3)
        ax.scatter([cal], [i], s=110, color=TEAL, zorder=3)
        ax.text(pub - 0.025, i, f"{pub:.2f}", ha="right", va="center", fontsize=10, fontweight="bold", color=NAVY)
        ax.text(cal + 0.025, i, f"{cal:.2f}", ha="left", va="center", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], color=INK, fontsize=10)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0, 0.5, 1])
    _save(fig, "fig4_abs_correlation.png")


def run(summary=None) -> dict:
    if summary is None:
        summary = json.loads((C.OUT / "summary.json").read_text())
    chart_signal()
    chart_decomposition(summary)
    chart_segments()
    chart_abs(summary)
    return {"charts": sorted(p.name for p in C.OUT.glob("fig*.png"))}
