"""
Step 4: daily profit and loss for each trend speed, after costs.

    position(market, t) = signal(t-1) x size(t) x asset-class weight x speed leverage(t)
    P&L(t)              = sum over markets of position x today's return
    cost(t)             = sum over markets of |change in position| x cost rate

Input  : data_clean/returns.csv, size.csv, signals.csv, markets.csv (steps 1-3)
Output : data_clean/positions.csv     position per date, speed, market
         outputs/pnl_daily.csv        gross, cost and net return per date and speed
         outputs/pnl_market.csv       net P&L per date, speed and market (for attribution)
         outputs/returns_summary.csv

Run from the project folder:  python 4_returns.py

For this file,

We calculate asset-class weights so each class carries equal risk. For example, there are 4 equity markets, so each equity position is multiplied by 1/16 (a quarter of the risk, split four ways). The P&L and costs are then calculated from these weighted positions, so each market's contribution is balanced against the other asset classes.

"""

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
OUT = Path("outputs")
ANNUAL = 252
TARGET = 0.10           # each speed's portfolio runs at 10% a year
VOL_SPAN = 60
SPEEDS = ["very fast", "fast", "medium", "slow", "very slow"]

# Key idea: costs per unit of notional traded, by asset class (spread + fees, one way).
# Fast speeds trade ~12x more than very slow, so costs decide whether speed pays.
COST = {"Equities": 0.0002, "Bonds": 0.0001, "Commodities": 0.0004, "Currencies": 0.0002}


def load():
    ret = pd.read_csv(CLEAN / "returns.csv", parse_dates=["date"], index_col="date")
    size = pd.read_csv(CLEAN / "size.csv", parse_dates=["date"], index_col="date")
    markets = pd.read_csv(CLEAN / "markets.csv", index_col="market")
    sig = pd.read_csv(CLEAN / "signals.csv", parse_dates=["date"])
    signals = {s: g.pivot(index="date", columns="market", values="signal").reindex(index=ret.index, columns=ret.columns)
               for s, g in sig.groupby("speed")}
    return ret, size, markets, signals


def class_weights(markets: pd.DataFrame) -> pd.Series:
    """Key idea: equal risk per asset class, then split evenly within it.
    Four correlated equity indices would otherwise act like one big bet."""
    n = markets.groupby("asset_class")["name"].transform("count")
    return (1 / markets["asset_class"].nunique()) / n


def speed_positions(sig, size, weights, ret):
    """Unscaled positions, then a leverage that targets 10% a year for the whole speed."""
    # Key idea: yesterday's signal, today's size: everything is known before today's open.
    raw = (sig.shift(1) * size * weights).fillna(0)
    simple = np.exp(ret.fillna(0)) - 1
    unscaled = (raw * simple).sum(axis=1)
    unscaled = unscaled.where(raw.abs().sum(axis=1).cumsum() > 0)     # no history before the first signal
    # Key idea: a portfolio-level volatility target, from past returns only, so fast and
    # slow speeds are compared at the same risk rather than at whatever risk they happen to run.
    vol = np.sqrt((unscaled ** 2).ewm(span=VOL_SPAN, min_periods=20).mean() * ANNUAL).shift(1)
    lev = (TARGET / vol).clip(upper=20)
    return raw.mul(lev, axis=0)


def pnl(pos, ret, cost_rate):
    simple = np.exp(ret.fillna(0)) - 1
    gross = pos * simple
    cost = pos.diff().fillna(pos).abs() * cost_rate   # trading = change in position (day 1: opening it)
    return gross, cost


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    curve = (1 + r).cumprod()
    dd = curve / curve.cummax() - 1
    return {"annual return %": 100 * r.mean() * ANNUAL, "annual vol %": 100 * r.std() * np.sqrt(ANNUAL),
            "Sharpe": r.mean() / r.std() * np.sqrt(ANNUAL), "max drawdown %": 100 * dd.min()}


def check(daily, market_net):
    # P&L adds up: the market contributions sum to each speed's total
    by_speed = market_net.groupby(["date", "speed"])["net"].sum().unstack()
    net = daily.xs("net", axis=1, level=1)
    assert np.allclose(by_speed.reindex(index=net.index, columns=net.columns).fillna(0), net.fillna(0)), "P&L doesn't add up"
    vol = daily.xs("gross", axis=1, level=1).std() * np.sqrt(ANNUAL)
    assert vol.between(0.08, 0.13).all(), f"speed volatility off target: {vol.round(3).to_dict()}"


def main():
    ret, size, markets, signals = load()
    w = class_weights(markets)
    rate = markets["asset_class"].map(COST)

    daily, contrib, positions = {}, [], []
    for speed in SPEEDS:
        pos = speed_positions(signals[speed], size, w, ret)
        start = pos.abs().sum(axis=1).gt(0).idxmax()          # first day with a position
        pos = pos.loc[start:].fillna(0)
        gross, cost = pnl(pos, ret.loc[start:], rate)
        daily[(speed, "gross")] = gross.sum(axis=1)
        daily[(speed, "cost")] = cost.sum(axis=1)
        daily[(speed, "net")] = gross.sum(axis=1) - cost.sum(axis=1)
        contrib.append((gross - cost).stack().rename("net").reset_index().assign(speed=speed))
        positions.append(pos.rename_axis("date").stack().rename("position").reset_index().rename(columns={"level_1": "market"}).assign(speed=speed))

    daily = pd.DataFrame(daily)
    market_net = pd.concat(contrib).rename(columns={"level_1": "market"})
    check(daily, market_net)

    summary = pd.DataFrame({s: {**stats(daily[(s, "net")]),
                                "gross return %": 100 * daily[(s, "gross")].mean() * ANNUAL,
                                "costs % a year": 100 * daily[(s, "cost")].mean() * ANNUAL} for s in SPEEDS}).T
    print(f"Net of costs, {daily.index[0].date()} to {daily.index[-1].date()}; each speed targets {TARGET:.0%} a year\n")
    print(summary.round(2).to_string())
    print("\nAll checks passed.")

    OUT.mkdir(exist_ok=True)
    flat = daily.copy(); flat.columns = [f"{s}|{k}" for s, k in daily.columns]
    flat.rename_axis("date").to_csv(OUT / "pnl_daily.csv")
    market_net[["date", "speed", "market", "net"]].to_csv(OUT / "pnl_market.csv", index=False)
    pd.concat(positions)[["date", "speed", "market", "position"]].to_csv(CLEAN / "positions.csv", index=False)
    summary.to_csv(OUT / "returns_summary.csv")


if __name__ == "__main__":
    main()
