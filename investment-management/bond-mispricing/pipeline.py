"""
Run the whole bond project, steps 1 to 9, in order.

    1_cleaning.py  join the three Reserve Bank files            -> data_clean/yields.csv, bonds.csv
    2_pricing.py   yields into prices, coupons included         -> price.csv, dv01.csv, value.csv
    3_curves.py    what four models say each bond should yield  -> gap_*.csv
    4_trades.py    a hedged trade for every bond, every month   -> trades.csv
    5_real.py      is it real?           do the models agree
    6_costs.py     is it worth trading?  what is left after costs
    7_fading.py    is it still working?  how fast gaps close, and which get stuck
    8_trust.py     the main test: do the three checks pick better trades
    9_cases.py     the examples on the page, and every bond on the latest day

bond_tools.py holds the bond maths, trust.py the signal and checks, rules.json the fixed choices.
Each step checks its own results and stops on a problem.

Run from the project folder:  python pipeline.py      (about 4 minutes)
"""

import subprocess
import sys
import time
from pathlib import Path

STEPS = ["1_cleaning.py", "2_pricing.py", "3_curves.py", "4_trades.py", "5_real.py",
         "6_costs.py", "7_fading.py", "8_trust.py", "9_cases.py"]
RAW = ["f16.xlsx", "f16hist-2009-2013.xls", "f16hist.xls"]


def main() -> None:
    missing = [f for f in RAW if not (Path("data_raw") / f).exists()]
    if missing:
        sys.exit(f"Missing from data_raw/: {', '.join(missing)} (see data_raw/README.md)")
    for step in STEPS:
        print(f"\n{'=' * 72}\n{step}\n{'=' * 72}", flush=True)
        start = time.time()
        if subprocess.run([sys.executable, step]).returncode != 0:
            sys.exit(f"\nStopped: {step} failed. Fix it and run the pipeline again.")
        print(f"[{step} done in {time.time() - start:.0f}s]", flush=True)
    print(f"\n{'=' * 72}\nAll {len(STEPS)} steps ran and every check passed.\n{'=' * 72}")


if __name__ == "__main__":
    main()
