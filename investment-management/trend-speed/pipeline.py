"""
Run the whole trend-speed project, steps 1 to 9, in order.

    1_cleaning.py     load and clean the 12 downloads         -> data_clean/returns.csv, markets.csv
    2_scaling.py      volatility and risk sizing (10% a year)  -> data_clean/vol.csv
    3_signals.py      five trend speeds                        -> data_clean/signals.csv
    4_returns.py      P&L for each speed, after costs          -> outputs/pnl.csv
    5_attribution.py  drawdown and recovery, by speed and asset class
    6_blend.py        walk-forward blends of the five speeds
    7_positions.py    today's positions at each speed
    8_warning.py      does disagreement between speeds warn of slow-trend losses?
    9_morning.py      the morning check: hold/review per market, drawdown gauge, changes

Each step checks its own inputs and outputs and stops on a problem. Steps that are
still empty are skipped with a note, so the pipeline runs while you build it.

Run from the project folder:  python pipeline.py
"""

import subprocess
import sys
import time
from pathlib import Path

STEPS = ["1_cleaning.py", "2_scaling.py", "3_signals.py", "4_returns.py",
         "5_attribution.py", "6_blend.py", "7_positions.py", "8_warning.py", "9_morning.py"]

RAW = ["es", "nikkei", "spi", "stoxx", "ty", "bund", "gold", "crude", "copper", "aud", "jpy", "eur"]


def main() -> None:
    missing = [f"{k}.csv" for k in RAW if not (Path("data_raw") / f"{k}.csv").exists()]
    if missing:
        sys.exit(f"Missing from data_raw/: {', '.join(missing)}")

    ran = 0
    for step in STEPS:
        if not Path(step).exists() or not Path(step).read_text().strip():
            print(f"\n[{step} is empty - skipped]")
            continue
        print(f"\n{'=' * 72}\n{step}\n{'=' * 72}")
        start = time.time()
        if subprocess.run([sys.executable, step]).returncode != 0:
            sys.exit(f"\nStopped: {step} failed. Fix it and run the pipeline again.")
        print(f"[{step} done in {time.time() - start:.1f}s]")
        ran += 1

    print(f"\n{'=' * 72}\n{ran} of {len(STEPS)} steps ran and every check passed.\n{'=' * 72}")


if __name__ == "__main__":
    main()
