"""
Step 7: where each speed stands today, and where the speeds disagree.

For each market: the signal at every speed at the latest close, how many speeds are
long vs short, and the blended view using the past-Sharpe weights from step 6.
Disagreement is the interesting part: it is where the choice of speed matters.

Input  : data_clean/signals.csv, markets.csv (steps 1, 3), outputs/blend_weights.csv (step 6)
Output : outputs/positions_today.csv

Run from the project folder:  python 7_positions.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
OUT = Path("outputs")
SPEEDS = ["very fast", "fast", "medium", "slow", "very slow"]
BLEND = "past Sharpe"


def main():
    sig = pd.read_csv(CLEAN / "signals.csv", parse_dates=["date"]).dropna()
    names = pd.read_csv(CLEAN / "markets.csv", index_col="market")
    last = sig["date"].max()
    today = sig[sig["date"] == last].pivot(index="market", columns="speed", values="signal")[SPEEDS]

    w = pd.read_csv(OUT / "blend_weights.csv", parse_dates=["date"])
    w = w[w["rule"] == BLEND].set_index("date")[SPEEDS].iloc[-1]

    out = today.copy()
    out["speeds long"] = (today > 0).sum(axis=1)
    out["speeds short"] = (today < 0).sum(axis=1)
    out["blended"] = today @ w                                  # weights from step 6, set from past data
    # Key idea: agreement score: +1 all speeds long, -1 all short, near 0 = speeds disagree
    out["agreement"] = np.sign(today).mean(axis=1)
    out["view"] = np.select([out["agreement"] >= 0.6, out["agreement"] <= -0.6],
                            ["trend up", "trend down"], "speeds disagree")
    out.insert(0, "asset class", names["asset_class"])
    out.index = names.loc[out.index, "name"]
    out = out.sort_values(["asset class", "blended"])

    assert len(out) == len(names), "a market is missing a signal at the latest close"
    assert np.isclose(w.sum(), 1), "blend weights should sum to 1"

    pd.set_option("display.width", 170)
    print(f"Signals at the {last.date()} close (+ long, - short, capped at +/-2); "
          f"blend = {BLEND} weights " + ", ".join(f"{k} {v:.0%}" for k, v in w.items()) + "\n")
    print(out.round(2).to_string())
    split = out[out["view"] == "speeds disagree"].index.tolist()
    print(f"\nSpeeds disagree on: {', '.join(split) if split else 'none'}")

    out.rename_axis("market").to_csv(OUT / "positions_today.csv")


if __name__ == "__main__":
    main()
