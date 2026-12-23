"""
Run the whole project in order. Each step checks its own results and stops on a problem.

    1_cleaning.py     Reads the Reserve Bank's file, one sheet per state
    2_pricing.py      Turns yields into prices, coupons included
    3_curves.py       Fits four models a day for each state
    4_trades.py       Hedges each bond with its own state's neighbours, starting the next day
    5_results.py      Tests the three checks
    6_cases.py        The examples on the page, and every bond on the latest day

Run from the project folder:  python pipeline.py      (about 6 minutes)
"""

import subprocess
import sys
from pathlib import Path

STEPS = ["1_cleaning.py", "2_pricing.py", "3_curves.py", "4_trades.py", "5_results.py", "6_cases.py"]
RAW = ["f16-1-semis.xlsx", "f16.xlsx"]


def main() -> None:
    missing = [f for f in RAW if not (Path("data_raw") / f).exists()]
    if missing:
        sys.exit(f"Missing from data_raw/: {', '.join(missing)} (see data_raw/README.md)")
    for step in STEPS:
        print(f"\n{'=' * 60}\n{step}\n{'=' * 60}", flush=True)
        if subprocess.run([sys.executable, step]).returncode != 0:
            sys.exit(f"\nStopped: {step} failed.")
    print(f"\nAll {len(STEPS)} steps ran and every check passed.")


if __name__ == "__main__":
    main()
