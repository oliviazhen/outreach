"""Charts for the memo and website, styled the way research and central-bank publications do it.

House style (applied to every chart):
  - A headline title that states the finding, top left, with a plain subtitle for what and units.
  - A source line bottom left.
  - Recessive axes: no top or right spine, light horizontal gridlines only.
  - Blue for the data, red only for thresholds and losses, grey for context (stress episodes, regime breaks).
  - Diverging blue-to-red maps have a grey midpoint at zero. Magnitude maps use one blue hue.
  - Direct labels and short annotations instead of legends where possible.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from . import config

# Palette (validated: blue and red separate under colour-blindness; grey carries context only).
BLUE = "#257de0"
BLUE_DARK = "#1757ac"
BLUE_LIGHT = "#cce3fd"
RED = "#ec4647"
GREY = "#9c9c9c"
GREY_LIGHT = "#e6e6e6"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"

DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#0f4a96", BLUE, "#efefef", RED, "#a32d2d"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", BLUE_LIGHT, "#6aabf1", BLUE, "#0e3d7e"])

SOURCE = "Source: Electricity Authority final energy prices (EMI), author's analysis."
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": "#bdbdbd",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def _frame(fig, title: str, subtitle: str, source: str = SOURCE, note: str | None = None) -> None:
    """Headline title and subtitle top left, source (and optional note) bottom left."""
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / h, title, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.45 / h, subtitle, ha="left", va="top", fontsize=10.5, color=INK_2)
    foot = source if not note else f"{note}\n{source}"
    fig.text(0.01, 0.06 / h, foot, ha="left", va="bottom", fontsize=8, color=INK_2)


def _save(fig, name: str, top_in: float = 0.95, bottom_in: float = 0.6, left: float = 0.08,
          right: float = 0.97) -> Path:
    """Margins given in inches at top and bottom, so the title block and source line always fit."""
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - top_in / h, bottom=bottom_in / h, left=left, right=right)
    path = config.OUT_DIR / name
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _money(x: float) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    return f"{sign}${x/1e6:.1f}m" if x >= 1e6 else f"{sign}${x/1e3:,.0f}k"


# ---------------------------------------------------------------- heat maps

def heatmap(table: pd.DataFrame, title: str, subtitle: str, name: str,
            kind: str = "diverging", label: str = "$/MWh") -> Path:
    """Hour of day (rows) by calendar month (columns).

    kind='diverging' for the signed gap (blue = Benmore dearer, red = Otahuhu dearer, grey = zero).
    kind='sequential' for a share or magnitude (light to dark blue).
    """
    t = table.reindex(index=range(24), columns=range(1, 13))
    vals = t.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.grid(False)
    if kind == "diverging":
        lim = float(np.nanpercentile(np.abs(vals), 98)) or 1.0
        im = ax.imshow(vals, aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim))
    else:
        im = ax.imshow(vals, aspect="auto", cmap=SEQUENTIAL, vmin=0, vmax=np.nanmax(vals))
    ax.set_xticks(range(12), MONTHS)
    ax.set_yticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # Mark the morning and evening peaks.
    for lo, hi in [(7, 10), (17, 21)]:
        ax.axhspan(lo - 0.5, hi - 0.5, xmin=1.0, xmax=1.012, color=INK, clip_on=False)
    ax.text(12.0, 8, " Morning\n peak", va="center", fontsize=8, color=INK_2)
    ax.text(12.0, 18.5, " Evening\n peak", va="center", fontsize=8, color=INK_2)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.07, aspect=50)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8, colors=INK_2)
    cb.set_label(label, color=INK_2, fontsize=9)
    _frame(fig, title, subtitle)
    return _save(fig, name, bottom_in=0.5, right=0.9)


# ---------------------------------------------------------------- distribution

def histogram(hh: pd.DataFrame, name: str = "gap_histogram.png") -> Path:
    gap = hh["gap"]
    share_over = 100 * (gap.abs() > 20).mean()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.arange(-200, 202, 4)
    counts, edges = np.histogram(gap.clip(-200, 200), bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    colours = [BLUE if abs(c) <= 20 else BLUE_DARK for c in centres]
    ax.bar(centres, counts, width=3.4, color=colours, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlim(-205, 205)
    for x in (-20, 20):
        ax.axvline(x, color=RED, lw=1, ls=(0, (3, 2)))
    ax.text(22, ax.get_ylim()[1] * 0.6, "$20", color=RED, fontsize=8.5)
    ax.annotate("Otahuhu dearer", xy=(120, counts[centres > 100].mean()), xytext=(120, counts.max() / 8),
                ha="center", fontsize=8.5, color=INK_2)
    ax.annotate("Benmore dearer", xy=(-120, 1), xytext=(-120, counts.max() / 8),
                ha="center", fontsize=8.5, color=INK_2)
    ax.set_xlabel("Otahuhu minus Benmore, $/MWh (values beyond ±200 grouped at the edges)")
    ax.set_ylabel("Half-hours (log scale)")
    _frame(fig, f"The gap passes $20 in {share_over:.0f}% of half-hours, and the tails are long",
           f"Distribution of half-hourly price gaps, {hh['date'].min():%b %Y} to {hh['date'].max():%b %Y}")
    return _save(fig, name)


# ---------------------------------------------------------------- over time

def monthly_share_chart(share: pd.Series, name: str = "monthly_share_over_20.png") -> Path:
    x = share.index.to_timestamp()
    rtp = pd.Timestamp(config.RTP_START)
    before = share[x < rtp].mean()
    after = share[x >= rtp].mean()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(x, share.values, color=BLUE, lw=1.6)
    ax.axvspan(rtp, x.max() + pd.Timedelta(days=20), color=GREY_LIGHT, alpha=0.6, lw=0)
    ax.hlines(before, x.min(), rtp, color=INK, lw=1.2, ls=(0, (4, 2)))
    ax.hlines(after, rtp, x.max(), color=INK, lw=1.2, ls=(0, (4, 2)))
    ax.text(x.min(), before + 3, f"Average before: {before:.0f}%", fontsize=8.5, color=INK)
    ax.text(rtp + pd.Timedelta(days=30), after + 3, f"Average since: {after:.0f}%", fontsize=8.5, color=INK)
    ax.text(rtp + pd.Timedelta(days=30), ax.get_ylim()[1] * 0.97, "Real-time pricing", fontsize=8.5,
            color=INK_2, va="top")
    last_x, last_y = x[-1], share.values[-1]
    ax.scatter([last_x], [last_y], s=30, color=BLUE, zorder=3)
    ax.annotate(f"{last_x:%b %Y}: {last_y:.0f}%", (last_x, last_y), xytext=(-8, 8),
                textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    ax.set_ylabel("% of half-hours with gap above $20")
    ax.set_ylim(0, max(100, share.max() * 1.1))
    _frame(fig, f"The hedge breaks more often since real-time pricing: {before:.0f}% to {after:.0f}% of half-hours",
           "Share of half-hours each month where Otahuhu and Benmore prices differ by more than $20/MWh")
    return _save(fig, name)


def monthly_cost_chart(monthly: pd.DataFrame, name: str = "monthly_gap_cost.png",
                       start: str = "2018-01") -> Path:
    """Signed bars: dollar effect on a 12 MW hedge across locations, against its trailing 12-month average."""
    m = monthly.copy()
    m.index = pd.PeriodIndex(m.index, freq="M")
    m = m[m.index >= pd.Period(start, "M")].dropna(subset=["dollars_vs_12m_avg"])
    x = m.index.to_timestamp()
    y = m["dollars_vs_12m_avg"].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, y, width=24, color=np.where(y >= 0, RED, BLUE), linewidth=0)
    ax.axhline(0, color=INK, lw=0.8)
    for idx in np.argsort(-np.abs(y))[:3]:
        ax.annotate(f"{x[idx]:%b %Y}\n{_money(y[idx])}", (x[idx], y[idx]),
                    xytext=(0, 6 if y[idx] > 0 else -6), textcoords="offset points",
                    ha="center", va="bottom" if y[idx] > 0 else "top", fontsize=8.5, color=INK)
    lim = np.abs(y).max() * 1.3
    ax.set_ylim(-lim, lim)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _money(v)))
    ax.set_ylabel(f"Gain or loss on a {config.POSITION_MW} MW hedge")
    ax.text(0.99, 0.97, "Otahuhu dearer than usual", transform=ax.transAxes, ha="right", va="top",
            color=RED, fontsize=8.5)
    ax.text(0.99, 0.03, "Benmore dearer than usual", transform=ax.transAxes, ha="right", va="bottom",
            color=BLUE, fontsize=8.5)
    worst = x[int(np.argmax(np.abs(y)))]
    _frame(fig, f"Gap swings are worth hundreds of thousands a month on a {config.POSITION_MW} MW hedge",
           "Monthly average gap against its trailing 12-month average, converted to dollars",
           note=f"Illustrative: assumes a {config.POSITION_MW} MW monthly position hedged at the other location. "
                f"Largest swing shown: {worst:%b %Y}.")
    return _save(fig, name, bottom_in=0.85)


# ---------------------------------------------------------------- stress

def gap_stress_chart(under_stress: pd.DataFrame, name: str = "gap_under_stress.png") -> Path:
    labels = ["Normal prices", "Otahuhu above $200"]
    vals = under_stress["share_abs_gap_over_20_pct"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(labels, vals, color=[GREY, BLUE], height=0.55)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 100)
    for i, v in enumerate(vals):
        ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_xlabel("% of half-hours with gap above $20")
    ax.invert_yaxis()
    ratio = vals[1] / vals[0] if vals[0] else float("nan")
    _frame(fig, f"When prices are high, the hedge fails {ratio:.1f} times as often",
           "Share of half-hours with a gap above $20/MWh, by Otahuhu price level")
    return _save(fig, name, left=0.24)


def timeline(daily: pd.DataFrame, signals: pd.DataFrame, eps: pd.DataFrame,
             name: str = "stress_timeline.png") -> Path:
    """Two panels on one time axis: prices against the price triggers, and volatility against its trigger."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True, height_ratios=[2, 1])
    for _, ep in eps.iterrows():
        for a in (a1, a2):
            a.axvspan(pd.Timestamp(ep["start"]), pd.Timestamp(ep["end"]) + pd.Timedelta(days=1),
                      color=GREY_LIGHT, lw=0, zorder=0)
    a1.plot(daily.index, daily["max_avg"], color="#b8b8b8", lw=0.5)
    a1.plot(signals.index, signals["forward_proxy"], color=BLUE, lw=1.6)
    for lvl in config.PRICE_TRIGGERS:
        a1.axhline(lvl, color=RED, lw=1, ls=(0, (3, 2)))
        a1.text(daily.index[-1], lvl, f"${lvl} trigger", color=RED, fontsize=8.5, ha="right", va="bottom")
    a1.text(0.01, 0.97, "30-day average, a stand-in for futures settlements", transform=a1.transAxes,
            color=BLUE, fontsize=8.5, va="top")
    a1.text(0.01, 0.90, "Daily price", transform=a1.transAxes, color=GREY, fontsize=8.5, va="top")
    a1.set_ylabel("$/MWh")
    a1.set_ylim(0, min(daily["max_avg"].max() * 1.15, 1500))

    thr = signals.attrs.get("vol_threshold", np.nan)
    a2.plot(signals.index, signals["realised_vol"], color=BLUE, lw=1)
    a2.axhline(thr, color=RED, lw=1, ls=(0, (3, 2)))
    a2.text(signals.index[-1], thr, "Volatility trigger", color=RED, fontsize=8.5, ha="right", va="bottom")
    cut = pd.Timestamp(config.CALIBRATION_END)
    a2.axvline(cut, color=INK, lw=0.8)
    a2.text(cut, a2.get_ylim()[1] * 0.95, "  Test period begins", fontsize=8.5, color=INK_2, va="top")
    a2.set_ylabel("20-day volatility")
    fig.align_ylabels([a1, a2])
    _frame(fig, "Fixed triggers miss most stress: price is too slow, volatility too jumpy",
           f"Grey bands are stress episodes (daily average above ${config.STRESS_DAILY_AVG}/MWh at either location)",
           note="Triggers use only information available the day before.")
    return _save(fig, name, bottom_in=0.75)


def trigger_chart(scores: pd.DataFrame, name: str = "trigger_scores.png") -> Path:
    """Small multiples, one measure per panel, so no panel needs a second axis."""
    names = {"price_500": "Price $500", "price_750": "Price $750", "volatility": "Volatility", "combined": "Either"}
    s = scores.set_index("trigger").reindex(list(names))
    labels = [names[i] for i in s.index]
    eps = int(s["episodes"].max())
    panels = [
        ("warned_episodes", f"Episodes warned early (of {eps})", "{:.0f}", BLUE, eps),
        ("false_alarm_pct", "False alarms (%)", "{:.0f}%", RED, 100),
        ("days_on_pct", "Days in stress mode (%)", "{:.1f}%", GREY, max(25, s["days_on_pct"].max() * 1.2)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, gridspec_kw={"wspace": 0.15})
    for ax, (col, ttl, fmt, colr, xmax) in zip(axes, panels):
        v = s[col].to_numpy(dtype=float)
        ax.barh(labels, np.nan_to_num(v), color=colr, height=0.55)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x")
        ax.set_xlim(0, xmax * 1.15)
        ax.set_title(ttl, loc="left", fontsize=10, color=INK)
        for i, val in enumerate(v):
            ax.text((0 if np.isnan(val) else val) + xmax * 0.02, i, "–" if np.isnan(val) else fmt.format(val),
                    va="center", fontsize=9, color=INK)
    axes[0].invert_yaxis()
    _frame(fig, "No fixed trigger warns early without crying wolf",
           f"Trigger performance on the test period after {config.CALIBRATION_END[:4]}")
    path = _save(fig, name, top_in=1.25, left=0.1)
    return path
