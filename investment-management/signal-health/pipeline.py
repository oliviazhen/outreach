"""
Run the whole project in order. Each step checks its own results and stops on a problem.

    1_measure.py      Measures every signal before, between and after publication
    2_checks.py       Tests the three checks
    3_cases.py        The examples on the page

Run from the project folder:  python pipeline.py      (about 1 minute)
"""

import subprocess
import sys
from pathlib import Path

STEPS = ["1_measure.py", "2_checks.py", "3_cases.py"]
RAW = ["PredictorLSretWide.parquet", "SignalDoc.csv"]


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
