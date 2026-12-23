"""Stage 5: the volatility risk premium, recent and long-run.

Usage
  python premium.py
      Reads data/clean/daily_vol.csv (recent layer, from surface.py) and
      data/raw/vhsi.csv + data/raw/hsi_index.csv (long layer), then writes
      data/clean/premium.csv, results/premium_summary.csv, results/premium_by_regime.csv,
      results/premium_by_year.csv and charts in figures/.

Two layers
  recent  your own 30-day implied vol from HKEX options, realised vol from front-month futures
  long    VHSI as implied vol, realised vol from Hang Seng Index closes

The premium
  vrp_var = iv^2 - rv_fwd^2   in squared vol points. This is what a variance swap pays.
  vrp_vol = iv - rv_fwd       in vol points. Easier to talk about.

Design principles
  1. Same method for both layers. Each layer is built from different sources, then passes
     through one shared function (add_premium), so the two are directly comparable.
  2. No look-ahead in labels. Regimes use last month's realised vol, which is known on the day.
  3. Honest statistics. Every t-stat is Newey-West with 21 lags, because neighbouring days
     share 20 of their 21-day windows and ordinary t-stats would overstate confidence.
  4. Variance for testing, vol points for explaining. Variance is what a variance swap pays
     and what the literature studies (Carr and Wu 2009). Vol points are easier to read.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # saves charts to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vol_tools import COLOURS, GREY, WINDOW, nw_mean, realised_vol, style_axes

CLEAN_DIR = Path("data/clean")
RAW_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")
REGIMES = ["calm", "normal", "stressed"]


# ---------- Step 1. Recent layer ----------

def recent_premium() -> pd.DataFrame:
    """Recent layer. Own 30-day implied vol from HKEX options against futures-based realised vol.
    iv30 is renamed to iv so both layers share column names and can use the same functions."""
    d = pd.read_csv(CLEAN_DIR / "daily_vol.csv", parse_dates=["date"])
    d = d.rename(columns={"iv30": "iv"})[["date", "iv", "ret", "rv_past", "rv_fwd"]]
    d["layer"] = "recent"
    return add_premium(d)


# ---------- Step 2. Long layer ----------

def long_premium() -> pd.DataFrame:
    """Long layer. HKEX's data only covers one calm year, so this layer uses VHSI
    (expected volatility) and Hang Seng Index prices (actual volatility) to reach back
    to 2001 and include crashes like 2008 and 2020.

    VHSI is a fair substitute because HKEX builds it with the same method as surface.py
    (own iv30 of 19.07 against VHSI of 19.15 on 11 Dec 2026). Index closes stand in for
    futures because no old daily futures reports are available.

    Actual volatility is measured on every trading day before matching to VHSI, so
    missing VHSI days don't merge two days of movement into one.

    iv30 is the market's forecast of volatility over the next 30 calendar days - no weekends or holiday
    
    """

    # Realised vol first, on the full index history, using the same 21-day method as surface.py
    hsi = pd.read_csv(RAW_DIR / "hsi_index.csv", parse_dates=["date"]).sort_values("date")
    hsi = hsi.dropna(subset=["close"]).drop_duplicates("date").set_index("date")
    ret = np.log(hsi["close"]).diff().rename("ret")
    rv = pd.concat([ret, realised_vol(ret)], axis=1)

    # Then attach VHSI, keeping only days that have both
    vhsi = pd.read_csv(RAW_DIR / "vhsi.csv", parse_dates=["date"])[["date", "close"]]
    vhsi = vhsi.rename(columns={"close": "iv"}).dropna().drop_duplicates("date")
    d = vhsi.merge(rv.reset_index(), on="date", how="inner").sort_values("date")
    d["layer"] = "long"
    return add_premium(d)


def add_premium(d: pd.DataFrame) -> pd.DataFrame:

    """Shared last step for both layers. Adds the premium in variance and vol points,
    and labels each day calm, normal or stressed using last month's realised vol.
    Writing this once guarantees both layers are measured the same way."""
    d = d.copy()   # never change the caller's table by accident

    d["vrp_var"] = d["iv"] ** 2 - d["rv_fwd"] ** 2 #profit a seller could actually lock in
    d["vrp_vol"] = d["iv"] - d["rv_fwd"]

    # Regime uses rv_past, which is known on the day, so no future information leaks in - this is a more objective record
    # Thirds are taken within each layer - use quartile measures


    # Importantly, these cut-offs are not a form of look ahead since they reporesnet only a way of describing the data and are not used to provide nay forecast


    d["regime"] = pd.qcut(d["rv_past"], 3, labels=REGIMES)
    return d.reset_index(drop=True)


# ---------- Step 3. Is the premium real? ----------

def summary(d: pd.DataFrame) -> dict:
    """Headline numbers for one layer. Average premium, how often sellers earned it,
    the worst day, and a Newey-West t-stat that allows for overlapping 21-day windows.
    The last 21 days have no outcome yet, so they are dropped rather than guessed."""
    x = d.dropna(subset=["vrp_var"])
    mean_var, t_var, p_var = nw_mean(x["vrp_var"])   # formal test, in variance
    mean_vol, t_vol, _ = nw_mean(x["vrp_vol"])       # same idea, in readable vol points
    return {"layer": d["layer"].iloc[0],
            "start": x["date"].min().date(), "end": x["date"].max().date(), "days": len(x),
            "mean_iv": x["iv"].mean(), "mean_rv_fwd": x["rv_fwd"].mean(),
            "vrp_vol_mean": mean_vol, "vrp_vol_t": t_vol,
            "vrp_var_mean": mean_var, "vrp_var_t": t_var, "vrp_var_p": p_var,
            "share_positive": (x["vrp_var"] > 0).mean(),
            "worst_day_vrp_vol": x["vrp_vol"].min(),
            "worst_day": x.loc[x["vrp_vol"].idxmin(), "date"].date()}


# ---------- Step 4. What happens under stress? ----------

def by_regime(d: pd.DataFrame) -> pd.DataFrame:
    """Premium in calm, normal and stressed periods. Tests whether sellers are paid
    more when risk is higher, or lose more often (Cheng 2019). This is the table that
    speaks most directly to a market maker who must keep quoting in a sell-off."""
    rows = []
    for regime, g in d.dropna(subset=["vrp_var"]).groupby("regime", observed=True):
        # Newey-West needs enough days to be meaningful. With fewer than two windows
        # the mean is still reported but the t-stat is left blank rather than overstated.
        mean_vol, t_vol, _ = nw_mean(g["vrp_vol"]) if len(g) > WINDOW * 2 else (g["vrp_vol"].mean(), np.nan, np.nan)
        rows.append({"layer": d["layer"].iloc[0], "regime": regime, "days": len(g),
                     "rv_past_range": f"{g['rv_past'].min():.1f} to {g['rv_past'].max():.1f}",
                     "mean_iv": g["iv"].mean(), "mean_rv_fwd": g["rv_fwd"].mean(),
                     "vrp_vol_mean": mean_vol, "vrp_vol_t": t_vol,
                     # premium relative to price level, so calm and stressed periods compare fairly
                     "vrp_as_share_of_iv": (g["vrp_vol"] / g["iv"]).mean(),
                     "share_negative": (g["vrp_var"] < 0).mean()})
    return pd.DataFrame(rows)


def by_year(d: pd.DataFrame) -> pd.DataFrame:
    """Premium year by year, to see what happened in 2008, 2015 and 2020 and whether
    the recent premium is unusually thin compared with history."""
    x = d.dropna(subset=["vrp_var"])
    return (x.groupby(x["date"].dt.year)
             .agg(days=("iv", "size"), mean_iv=("iv", "mean"), mean_rv_fwd=("rv_fwd", "mean"),
                  vrp_vol_mean=("vrp_vol", "mean"), share_negative=("vrp_var", lambda v: (v < 0).mean()))
             .reset_index(names="year").assign(layer=d["layer"].iloc[0]))


# ---------- Step 5. Save and plot ----------

def plot_layer(d: pd.DataFrame, path: Path, title: str) -> None:
    """Figure 1. Expected vs actual vol on top, the premium shaded underneath.
    Blue where sellers earned, orange where they lost, so the losing episodes stand out."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    # realised drawn first and thinner, so implied stays visible on top
    top.plot(d["date"], d["rv_fwd"], color=COLOURS[1], linewidth=1.0, label="Realised vol, next 21 days (actual)")
    top.plot(d["date"], d["iv"], color=COLOURS[0], linewidth=1.4, label="Implied vol (expected)")
    top.set_ylabel("Vol points", fontsize=9)
    top.legend(frameon=False, fontsize=9, loc="upper left")
    top.set_title(title, fontsize=11, loc="left")

    x = d.dropna(subset=["vrp_vol"])
    bottom.fill_between(x["date"], 0, x["vrp_vol"], where=x["vrp_vol"] >= 0,
                        color=COLOURS[0], alpha=0.35, linewidth=0, label="Sellers earned")
    bottom.fill_between(x["date"], 0, x["vrp_vol"], where=x["vrp_vol"] < 0,
                        color=COLOURS[1], alpha=0.5, linewidth=0, label="Sellers lost")
    bottom.axhline(0, color=GREY, linewidth=0.8)
    bottom.set_ylabel("Premium (vol pts)", fontsize=9)
    bottom.legend(frameon=False, fontsize=9, loc="lower left", ncol=2)
    for ax in (top, bottom):
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_regimes(regimes: pd.DataFrame, path: Path) -> None:
    """Figure 2. Average premium by regime, one set of bars per layer.
    If the stressed bars are no taller than the calm ones, sellers aren't paid extra for extra risk."""
    layers = list(regimes["layer"].unique())
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(layers)
    xs = np.arange(len(REGIMES))
    for i, layer in enumerate(layers):
        r = regimes[regimes["layer"] == layer].set_index("regime").reindex(REGIMES)
        bars = ax.bar(xs + i * width - 0.4 + width / 2, r["vrp_vol_mean"], width * 0.92,
                      color=COLOURS[i], label=f"{layer} layer")
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_xticks(xs, [r.capitalize() for r in REGIMES])
    ax.set_xlabel("Realised vol over the previous month, split into thirds", fontsize=9)
    ax.set_ylabel("Average premium (vol pts)", fontsize=9)
    ax.set_title("Does the premium grow when markets are stressed?", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    """Build both layers, save premium.csv for stage 6, then the tables and figures.
    If the long-layer files are missing, the recent layer still runs on its own."""


    # Within this function, the defintion of a stressed period is relative to each layer which is why we split each layer separately
    
    for folder in (RESULTS_DIR, FIG_DIR):
        folder.mkdir(exist_ok=True)

    layers = [recent_premium()]
    try:
        layers.append(long_premium())
    except FileNotFoundError as e:
        print(f"Long layer skipped, missing {e.filename}. Run download_history.py first.")

    # one combined file with a layer column, so later stages read a single table
    data = pd.concat(layers, ignore_index=True)
    data.to_csv(CLEAN_DIR / "premium.csv", index=False, float_format="%.6f")

    summ = pd.DataFrame([summary(d) for d in layers])
    regimes = pd.concat([by_regime(d) for d in layers], ignore_index=True)
    years = pd.concat([by_year(d) for d in layers], ignore_index=True)
    summ.to_csv(RESULTS_DIR / "premium_summary.csv", index=False, float_format="%.4f")
    regimes.to_csv(RESULTS_DIR / "premium_by_regime.csv", index=False, float_format="%.4f")
    years.to_csv(RESULTS_DIR / "premium_by_year.csv", index=False, float_format="%.4f")

    for d in layers:
        layer = d["layer"].iloc[0]
        name = "HKEX options, Oct 2025 onward" if layer == "recent" else "VHSI and Hang Seng Index"
        plot_layer(d, FIG_DIR / f"fig1_premium_{layer}.png", f"Expected vs actual volatility ({name})")
    plot_regimes(regimes, FIG_DIR / "fig2_premium_by_regime.png")

    pd.set_option("display.width", 140)
    print("Premium summary (t-stats are Newey-West with 21 lags)")
    print(summ[["layer", "start", "end", "days", "mean_iv", "mean_rv_fwd", "vrp_vol_mean",
                "vrp_var_mean", "vrp_var_t", "share_positive", "worst_day"]].round(2).to_string(index=False))
    print("\nPremium by regime")
    print(regimes[["layer", "regime", "days", "rv_past_range", "mean_iv", "mean_rv_fwd",
                   "vrp_vol_mean", "vrp_vol_t", "share_negative"]].round(2).to_string(index=False))
    if "long" in set(years["layer"]):
        print("\nLong layer by year")
        print(years[years["layer"] == "long"][["year", "mean_iv", "mean_rv_fwd", "vrp_vol_mean",
                                                "share_negative"]].round(2).to_string(index=False))
    print(f"\nSaved {CLEAN_DIR / 'premium.csv'}, tables in {RESULTS_DIR}/, charts in {FIG_DIR}/")


if __name__ == "__main__":
    main()