"""
Run the whole project in order. Each step checks its own results and stops on a problem.

    1_cleaning.py     Arranges the signals into daily and monthly tables
    2_comovement.py   Measures how tightly each group moves together
    3_results.py      Compares what followed tight, normal and loose months
    4_cases.py        The examples on the page, and where each group stood in December 2025

Run from the project folder:  python pipeline.py      (about 2 minutes)
"""

import subprocess
import sys
from pathlib import Path

STEPS = ["1_cleaning.py", "2_comovement.py", "3_results.py", "4_cases.py"]
RAW = ["aus_daily.zip", "aus_monthly.zip"]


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
