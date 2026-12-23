"""
Run the whole ASX pre-open project, steps 1 to 6, in order.

    1_cleaning.py    load and clean the downloads          -> data_clean/asx_daily.csv, audusd.csv
    2_overnight.py   overnight US and currency moves       -> data_clean/asx_overnight.csv
    3_direction.py   which way the ASX day goes            -> outputs/asx_direction*.csv
    4_magnitude.py   how big the day is, and the flags     -> outputs/asx_magnitude.csv
    5_backtest.py    the flags vs an option seller's losses -> outputs/asx_backtest*.csv
    6_sheet.py       today's pre-open sheet                -> outputs/asx_sheet.csv

Each step checks its own inputs and outputs and stops on a problem, so if
this finishes, every check passed.

Run from the project folder:  python pipeline.py
"""

import subprocess
import sys
import time
from pathlib import Path

STEPS = ["1_cleaning.py", "2_overnight.py", "3_direction.py",
         "4_magnitude.py", "5_backtest.py", "6_sheet.py"]

EXPECTED = {
    "1_cleaning.py": ["data_clean/asx_daily.csv", "data_clean/audusd.csv"],
    "2_overnight.py": ["data_clean/asx_overnight.csv"],
    "3_direction.py": ["outputs/asx_direction.csv", "outputs/asx_direction_summary.csv"],
    "4_magnitude.py": ["outputs/asx_magnitude.csv"],
    "5_backtest.py": ["outputs/asx_backtest.csv", "outputs/asx_backtest_by_year.csv"],
    "6_sheet.py": ["outputs/asx_sheet.csv"],
}

RAW = ["asx200_2013_2026.csv", "asxvix_2013_2026.csv", "audusd_2013_2026.csv",
       "sp500_2013_2026.csv", "vix_2013_2026.csv"]


def main() -> None:
    missing = [f for f in RAW if not (Path("data_raw") / f).exists()]
    if missing:
        sys.exit(f"Missing from data_raw/: {', '.join(missing)}")

    for step in STEPS:
        print(f"\n{'=' * 72}\n{step}\n{'=' * 72}")
        start = time.time()
        before = {f: Path(f).stat().st_mtime if Path(f).exists() else 0 for f in EXPECTED[step]}
        result = subprocess.run([sys.executable, step])
        if result.returncode != 0:
            sys.exit(f"\nStopped: {step} failed. Fix it and run the pipeline again.")
        stale = [f for f in EXPECTED[step] if not Path(f).exists() or Path(f).stat().st_mtime <= before[f]]
        if stale:
            sys.exit(f"\nStopped: {step} ran but did not write {', '.join(stale)}")
        print(f"[{step} done in {time.time() - start:.1f}s]")

    print(f"\n{'=' * 72}\nAll six steps ran and every check passed.\n{'=' * 72}")


if __name__ == "__main__":
    main()