####Run the whole pipeline as one connected flow, from downloading the data to the backtest


import argparse
import gzip
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

RAW, CLEAN = Path("data/raw"), Path("data/clean")
VHSI_EXPORT = Path("data/HSI Volatility Historical Data.csv")
HKEX_START = "2025-10-01"   # earliest HKEX report still online when the archive was started

STAGES = {
    1: {"name": "Download",
        "does": "HKEX option and futures reports, Hang Seng Index closes and VHSI",
        "run": [["download_hkex.py", "download", "--start", HKEX_START, "--end", date.today().isoformat()],
                ["download_history.py", "--vhsi-file", str(VHSI_EXPORT)]],
        "needs": [VHSI_EXPORT],
        "makes": [RAW / "hsio", RAW / "hsif", RAW / "hsi_index.csv", RAW / "vhsi.csv"]},

        
    2: {"name": "Parse",  # Parse (stage 2) only changes the format. It copies every contract from the HKEX

        "does": "raw HKEX reports into tables",
        "run": [["parse_hkex.py"]],
        "needs": [RAW / "hsio", RAW / "hsif"],
        "makes": [CLEAN / "options.csv.gz", CLEAN / "futures.csv.gz"]},


    3: {"name": "Clean", # # Clean (stage 3) makes judgements. It adds expiry dates and futures prices, drops

        "does": "expiry dates, futures as the underlying, filters, Black-76 implied vol",
        "run": [["clean_hkex.py"]],
        "needs": [CLEAN / "options.csv.gz", CLEAN / "futures.csv.gz"],
        "makes": [CLEAN / "surface.csv.gz", CLEAN / "forwards.csv"]},


    4: {"name": "Surface",
        "does": "daily 30-day implied vol and realised vol",
        "run": [["surface.py"]],
        "needs": [CLEAN / "surface.csv.gz", CLEAN / "futures.csv.gz"],
        "makes": [CLEAN / "daily_vol.csv"]},
    5: {"name": "Premium",
        "does": "the premium for both layers, by regime and by year",
        "run": [["premium.py"]],
        "needs": [CLEAN / "daily_vol.csv", RAW / "vhsi.csv", RAW / "hsi_index.csv"],
        "makes": [CLEAN / "premium.csv"]},
    6: {"name": "Forecast",
        "does": "five models, strictly out of sample",
        "run": [["forecast.py"]],
        "needs": [CLEAN / "premium.csv"],
        "makes": [CLEAN / "forecasts.csv"]},
    7: {"name": "Evaluate",
        "does": "scores the forecasts, overall and by regime",
        "run": [["evaluate.py"]],
        "needs": [CLEAN / "forecasts.csv"],
        "makes": [Path("results/eval_overall.csv")]},
    8: {"name": "Backtest",
        "does": "variance swaps and delta-hedged straddles",
        "run": [["backtest.py"]],
        "needs": [CLEAN / "forecasts.csv", CLEAN / "options.csv.gz", CLEAN / "futures.csv.gz"],
        "makes": [Path("results/backtest_summary.csv")]},
}


def describe(path: Path) -> str:
    """One line on a file or folder, so each hand-over between stages is visible."""
    if path.is_dir():
        return f"{path}  ({sum(1 for _ in path.iterdir()):,} files)"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        rows = sum(1 for _ in f) - 1
    return f"{path}  ({rows:,} rows)"


def missing(paths: list[Path]) -> list[Path]:
    return [p for p in paths if not p.exists()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", type=int, default=1, choices=STAGES)
    parser.add_argument("--to", dest="end", type=int, default=8, choices=STAGES)
    args = parser.parse_args()

    for n in range(args.start, args.end + 1):
        stage = STAGES[n]
        print(f"\n===== Stage {n}. {stage['name']}: {stage['does']} =====", flush=True)

        gaps = missing(stage["needs"])
        if gaps:
            sys.exit(f"Stage {n} can't start, missing {', '.join(map(str, gaps))}. "
                     f"Run the earlier stages first, e.g. python run_all.py --from {max(n - 1, 1)}")

        t0 = time.time()
        for cmd in stage["run"]:
            if subprocess.run([sys.executable, *cmd]).returncode != 0:
                sys.exit(f"Stage {n} failed. Fix it, then rerun with --from {n}")

        gaps = missing(stage["makes"])
        if gaps:
            sys.exit(f"Stage {n} ran but didn't produce {', '.join(map(str, gaps))}")
        print(f"\n  Stage {n} done in {time.time() - t0:.0f}s, handing on")
        for p in stage["makes"]:
            print(f"    {describe(p)}")

    print("\nPipeline complete. Tables are in results/ and charts in figures/.")


if __name__ == "__main__":
    main()