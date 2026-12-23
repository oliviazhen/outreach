"""Write fake monthly price files in the Electricity Authority's layout, for testing only.

The prices are invented. They have daily and seasonal shape, occasional spikes, and evening
periods where Otahuhu separates from Benmore, so every part of the pipeline gets exercised.

    python make_mock_data.py --start 2015-01 --end 2026-11
"""

import argparse

import numpy as np
import pandas as pd

from nzgap import config

OTHER_NODES = ["HAY2201", "WKM2201", "ISL2201"]


def make(start: str, end: str, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(f"{start}-01", pd.Period(end, "M").end_time.normalize(), freq="D")

    level = np.empty(len(days))
    x = 0.0
    for i in range(len(days)):
        x = 0.97 * x + rng.normal(0, 0.08)
        level[i] = x
    winter = 1 + 0.35 * np.cos(2 * np.pi * (days.dayofyear - 200) / 365)
    base = 110 * winter * np.exp(level)

    stress = np.zeros(len(days))
    for _ in range(max(len(days) // 500, 3)):
        s = rng.integers(0, len(days) - 30)
        dur = rng.integers(5, 25)
        stress[s:s + dur] += rng.uniform(1.5, 5.0)

    rows = []
    for i, d in enumerate(days):
        n = 48
        if d.month == 4 and d.weekday() == 6 and d.day <= 7:
            n = 50
        if d.month == 9 and d.weekday() == 6 and d.day >= 24:
            n = 46
        p = np.arange(1, n + 1)
        shape = 1 + 0.25 * np.exp(-((p - 17) ** 2) / 8) + 0.4 * np.exp(-((p - 37) ** 2) / 10)
        ben = base[i] * (1 + stress[i]) * shape * rng.lognormal(0, 0.08, n)
        sep_prob = 0.06 + 0.25 * (stress[i] > 0)
        sep = (rng.random(n) < sep_prob) * rng.exponential(60, n) * (shape > 1.2)
        ota = ben * 1.03 + sep + rng.normal(0, 3, n)
        ota[rng.random(n) < 0.01] -= rng.exponential(40)
        date_str = d.strftime("%Y-%m-%d")
        for node, vals in [(config.NORTH, ota), (config.SOUTH, ben)] + [
            (nd, ben * rng.uniform(0.95, 1.1)) for nd in OTHER_NODES
        ]:
            for tp, v in zip(p, vals):
                rows.append((date_str, tp, node, round(float(v), 2)))
        if d == d + pd.offsets.MonthEnd(0):
            df = pd.DataFrame(rows, columns=["TradingDate", "TradingPeriod", "PointOfConnection",
                                             "DollarsPerMegawattHour"])
            df.to_csv(config.RAW_DIR / f"{d.strftime('%Y%m')}_FinalEnergyPrices.csv", index=False)
            rows = []
    print(f"Mock files written to {config.RAW_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01")
    ap.add_argument("--end", default="2026-11")
    a = ap.parse_args()
    make(a.start, a.end)
