"""Stage 8: would the forecasts have made money, and what happens under stress?

Usage
  python backtest.py
      Reads data/clean/forecasts.csv, data/clean/options.csv.gz and data/clean/futures.csv.gz
      and writes results/backtest_summary.csv, results/backtest_varswap_trades.csv,
      results/backtest_straddles.csv and figures/fig4_varswap_pnl.png, figures/fig5_straddles.png.

Two tests
  A. Variance swaps (both layers). Every 21 trading days, sell one month of variance at iv^2
     and receive realised variance. P&L per 1 unit of vega = (iv^2 - rv^2) / (2 iv), in vol points.
     This is the cleanest way to trade the premium, and VHSI makes it possible back to 2001.
  B. Delta-hedged straddles (recent layer, real HKEX prices). After each expiry, sell the
     at-the-money straddle of the next expiry, hedge its delta daily with futures and hold
     to expiry. This is close to what a market maker carries when they sell volatility.

Each test runs twice
  always   sell every month
  timed    sell only when the forecast premium is positive (model fixed in advance below)
The difference shows whether forecasting the premium helps avoid the losing months.
"""

# We want to find out whether or not a better option actually results in a better outcome for a trader

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from clean_hkex import black76_iv, expiry_date
from vol_tools import COLOURS, GREY, WINDOW, style_axes

CLEAN_DIR = Path("data/clean")
RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")

SIGNAL_MODEL = "har_iv"   # middle of the road stress aware model whcih is used to time the trades
RATE = 0.03
COST_PER_LEG = 3.0        # index points paid to cross the bid-ask on each option at entry (assumption)

#  3 points is the assumed loss from the gap on each option - straddle pays this twice

MIN_TRADING_DAYS = 10     # skip an expiry with fewer trading days than this left
MULTIPLIER = 50           # HK$ per index point for HSI options


# ---------- shared ----------

def stats(pnl: pd.Series, periods_per_year: float) -> dict:
    pnl = pnl.dropna()
    if pnl.empty:
        return {"trades": 0}
    cum = pnl.cumsum()
    sd = pnl.std()
    return {"trades": len(pnl), "mean": pnl.mean(), "stdev": sd,
            "sharpe": pnl.mean() / sd * np.sqrt(periods_per_year) if sd > 0 else np.nan,
            "hit_rate": (pnl > 0).mean(), "worst": pnl.min(), "best": pnl.max(),
            "max_drawdown": (cum - cum.cummax()).min(), "total": pnl.sum()}


# ---------- A. Variance swaps ----------

def varswap_trades(fc: pd.DataFrame) -> pd.DataFrame:

# Variance swaps, the clean, long test which are all reported on paper - no real swaps means we cannot isolate the costs and fees of trading swaps

    rows = []
    for layer, g in fc.groupby("layer"):

        g = g.dropna(subset=["y", f"vrp_hat_{SIGNAL_MODEL}"]).sort_values("date").iloc[::WINDOW]
        iv = np.sqrt(g["iv2"])
        pnl = 100 * (g["iv2"] - g["y"]) / (2 * iv)
                  # vol points per unit of vega
        rows.append(pd.DataFrame({"layer": layer, "date": g["date"], "regime": g["regime"],
                                  "iv": 100 * iv, "rv": 100 * np.sqrt(g["y"]),
                                  "signal": g[f"vrp_hat_{SIGNAL_MODEL}"], "pnl_always": pnl,
                                  "pnl_timed": pnl.where(g[f"vrp_hat_{SIGNAL_MODEL}"] > 0, 0.0)})) # timed strategy skips the months when the model forecasts a negative premium

    # we want to isolate the effect of the model on the pnl

    return pd.concat(rows, ignore_index=True)

# ---------- B. Delta-hedged straddles ----------

# It uses real HKEX prices for the options and futures

# HKEX only keeps about 14 months of reports, so there are only about 14 trades. That's too few to prove anything on its own.

# We should assess both to gauge a more accurate representation fo the model's performance

def b76_delta(F, K, tau, sigma, is_call):
    d1 = (np.log(F / K) + 0.5 * sigma**2 * tau) / (sigma * np.sqrt(tau))
    disc = np.exp(-RATE * tau)
    return disc * norm.cdf(d1) if is_call else -disc * norm.cdf(-d1)


def one_straddle(entry, month, expiry, opt, fut, days, hsi):
    o = opt[opt["contract_month"] == month]
    f = fut[fut["contract_month"] == month].set_index("date")["settle"]
    if entry not in f.index:
        return None
    F0 = f[entry]
    today = o[o["date"] == entry].pivot_table(index="strike", columns="cp", values="close").dropna()
    if today.empty or not {"C", "P"} <= set(today.columns):
        return None
    K = today.index[np.argmin(np.abs(today.index - F0))]
    C0, P0 = today.loc[K, "C"], today.loc[K, "P"]
    path = [d for d in days if entry <= d <= expiry]
    prices = o[o["strike"] == K].pivot_table(index="date", columns="cp", values="close")

    hedge_pnl, sig, h, F_prev = 0.0, {"C": None, "P": None}, 0.0, F0
    for d in path:
        F = f.get(d, np.nan)
        if np.isnan(F):
            continue
        hedge_pnl += h * (F - F_prev)
        F_prev = F
        tau = (expiry - d).days / 365
        if d == expiry or tau <= 0:
            break
        delta = 0.0
        for cp in ("C", "P"):
            px = prices.at[d, cp] if (d in prices.index and cp in prices.columns) else np.nan
            if not np.isnan(px):
                iv = black76_iv(np.array([px], float), F, K, tau, RATE, np.array([cp == "C"]))[0]
                if not np.isnan(iv):
                    sig[cp] = iv
            if sig[cp] is not None:
                delta += b76_delta(F, K, tau, sig[cp], cp == "C")
        h = delta   # short straddle has delta -h, so hold +h futures

    if expiry in f.index:
        FT, source = f[expiry], "futures settle"
    elif hsi is not None and expiry in hsi.index:
        FT, source = hsi[expiry], "HSI close"
    else:
        return None
    payoff = abs(FT - K)
    premium = C0 + P0
    pnl = premium - payoff + hedge_pnl - 2 * COST_PER_LEG
    return {"entry": entry, "expiry": expiry, "strike": K, "F0": F0, "FT": FT, "settle_source": source,
            "premium": premium, "payoff": payoff, "hedge_pnl": hedge_pnl,
            "pnl_unhedged": premium - payoff - 2 * COST_PER_LEG, "pnl_points": pnl,
            "pnl_hkd": pnl * MULTIPLIER, "return_on_premium": pnl / premium}


def straddle_trades(fc: pd.DataFrame) -> pd.DataFrame:
    opt = pd.read_csv(CLEAN_DIR / "options.csv.gz", usecols=["date", "contract_month", "strike", "cp", "close"],
                      parse_dates=["date", "contract_month"])
    fut = pd.read_csv(CLEAN_DIR / "futures.csv.gz", usecols=["date", "contract_month", "settle"],
                      parse_dates=["date", "contract_month"])
    fut = fut[fut["settle"] > 0]
    hsi_path = Path("data/raw/hsi_index.csv")
    hsi = pd.read_csv(hsi_path, parse_dates=["date"]).set_index("date")["close"] if hsi_path.exists() else None

    days = sorted(fut["date"].unique())
    months = sorted(fut["contract_month"].unique())
    expiries = {m: pd.Timestamp(expiry_date(m.date())) for m in months}
    signal = fc[fc["layer"] == "recent"].set_index("date")
    trades, entry = [], days[0]
    while True:
        later = [m for m in months if expiries[m] > entry
                 and sum(entry < d <= expiries[m] for d in days) >= MIN_TRADING_DAYS]
        if not later:
            break
        month = later[0]
        expiry = expiries[month]
        if expiry > days[-1]:
            break   # the last cycle hasn't finished yet
        t = one_straddle(entry, month, expiry, opt, fut, days, hsi)
        if t:
            s = signal.loc[entry] if entry in signal.index else None
            t["signal"] = s[f"vrp_hat_{SIGNAL_MODEL}"] if s is not None else np.nan
            t["regime"] = s["regime"] if s is not None else np.nan
            t["iv30"] = s["iv"] if s is not None else np.nan
            trades.append(t)
        nxt = [d for d in days if d > expiry]
        if not nxt:
            break
        entry = nxt[0]
    out = pd.DataFrame(trades)
    if not out.empty:
        # no forecast yet (first weeks of data) counts as "sell", only a negative forecast skips
        out["pnl_timed"] = out["pnl_points"].where(~(out["signal"] <= 0), 0.0)
    return out


# ---------- charts ----------

def plot_varswap(vs: pd.DataFrame, path: Path) -> None:
    layers = list(vs["layer"].unique())
    fig, axes = plt.subplots(1, len(layers), figsize=(6 * len(layers), 4), squeeze=False)
    for ax, layer in zip(axes[0], layers):
        g = vs[vs["layer"] == layer]
        ax.plot(g["date"], g["pnl_always"].cumsum(), color=COLOURS[0], linewidth=1.6, label="Sell every month")
        ax.plot(g["date"], g["pnl_timed"].cumsum(), color=COLOURS[1], linewidth=1.6, linestyle="--",
                label=f"Sell only when {SIGNAL_MODEL} forecasts a premium")
        ax.axhline(0, color=GREY, linewidth=0.8)
        ax.set_title(f"{layer.capitalize()} layer", fontsize=11, loc="left")
        ax.set_ylabel("Cumulative P&L (vol points per unit vega)", fontsize=9)
        style_axes(ax)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Selling one-month variance swaps", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_straddles(st: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    colours = [COLOURS[0] if s > 0 else GREY for s in st["signal"].fillna(1)]
    ax.bar(st["expiry"].dt.strftime("%b %y"), st["pnl_hkd"] / 1000, color=colours)
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_ylabel("P&L per straddle (HK$ thousand)", fontsize=9)
    ax.set_title("Delta-hedged short straddles, one per expiry (grey = signal said skip)",
                 fontsize=11, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    fc = pd.read_csv(CLEAN_DIR / "forecasts.csv", parse_dates=["date"])

    summary = []
    vs = varswap_trades(fc)
    vs.to_csv(RESULTS_DIR / "backtest_varswap_trades.csv", index=False, float_format="%.4f")
    for layer, g in vs.groupby("layer"):
        for strat in ("always", "timed"):
            summary.append({"test": "variance swap", "layer": layer, "strategy": strat,
                            "units": "vol pts per unit vega", **stats(g[f"pnl_{strat}"], 12)})
        stressed = g[g["regime"] == "stressed"]
        summary.append({"test": "variance swap", "layer": layer, "strategy": "always, stressed entries only",
                        "units": "vol pts per unit vega", **stats(stressed["pnl_always"], 12)})
    plot_varswap(vs, FIG_DIR / "fig4_varswap_pnl.png")

    st = straddle_trades(fc)
    if not st.empty:
        st.to_csv(RESULTS_DIR / "backtest_straddles.csv", index=False, float_format="%.4f")
        for strat, col in (("always", "pnl_hkd"), ("timed", None)):
            pnl = st["pnl_hkd"] if col else st["pnl_timed"] * MULTIPLIER
            summary.append({"test": "delta-hedged straddle", "layer": "recent", "strategy": strat,
                            "units": "HK$ per straddle", **stats(pnl, 12)})
        summary.append({"test": "delta-hedged straddle", "layer": "recent", "strategy": "always, unhedged",
                        "units": "HK$ per straddle", **stats(st["pnl_unhedged"] * MULTIPLIER, 12)})
        plot_straddles(st, FIG_DIR / "fig5_straddles.png")

    summ = pd.DataFrame(summary)
    summ.to_csv(RESULTS_DIR / "backtest_summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 160)
    print(f"Signal model: {SIGNAL_MODEL}. Option cost {COST_PER_LEG:g} points per leg. No other costs.")
    print(summ[["test", "layer", "strategy", "units", "trades", "mean", "sharpe", "hit_rate",
                "worst", "max_drawdown", "total"]].round(2).to_string(index=False))
    if not st.empty:
        print("\nStraddles")
        print(st[["entry", "expiry", "strike", "premium", "payoff", "hedge_pnl", "pnl_points",
                  "return_on_premium", "signal", "settle_source"]]
              .assign(entry=st["entry"].dt.date, expiry=st["expiry"].dt.date)
              .round(3).to_string(index=False))
    print("\nSharpe ratios on a handful of trades are noisy. Read them alongside the stage 7 tests.")
    print(f"Saved tables in {RESULTS_DIR}/ and figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
