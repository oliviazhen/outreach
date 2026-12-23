"""Download HKEX daily market reports for Hang Seng Index options and futures.

Usage
  python download_hkex.py probe
      Checks how far back HKEX keeps the options reports online.
  python download_hkex.py download --start 2026-12-01 --end 2026-12-11
      Downloads every trading day in the range. Safe to re-run, it skips files you already have.

Files are saved to data/raw/hsio/ (options) and data/raw/hsif/ (futures).
"""

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import requests

BASE = "https://www.hkex.com.hk/eng/stat/dmstat/dayrpt/{product}{yymmdd}.htm"
PRODUCTS = {
    "hsio": "Hang Seng Index options",
    "hsif": "Hang Seng Index futures",
}
RAW_DIR = Path("data/raw")
PAUSE_SECONDS = 0.6  # be polite to HKEX's servers
HEADERS = {"User-Agent": "Mozilla/5.0 (student research project; contact via University of Sydney)"}


def url_for(product: str, day: date) -> str:
    return BASE.format(product=product, yymmdd=day.strftime("%y%m%d"))


def fetch(session: requests.Session, product: str, day: date) -> bytes | None:
    """Return the report's bytes, or None if there is no report for that day (holiday or not kept)."""
    for attempt in range(3):
        try:
            resp = session.get(url_for(product, day), headers=HEADERS, timeout=30)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code == 200:
            return resp.content if b"DAILY MARKET REPORT" in resp.content else None
        time.sleep(2 * (attempt + 1))
    return None


def trading_days(start: date, end: date):
    day = start
    while day <= end:
        if day.weekday() < 5:  # Monday to Friday; holidays are skipped when no report exists
            yield day
        day += timedelta(days=1)


def download(start: date, end: date, products: list[str]) -> None:
    session = requests.Session()
    counts = {p: {"downloaded": 0, "skipped": 0, "missing": 0} for p in products}
    missing_log = []
    for day in trading_days(start, end):
        for product in products:
            out = RAW_DIR / product / f"{product}{day:%y%m%d}.htm"
            if out.exists():
                counts[product]["skipped"] += 1
                continue
            content = fetch(session, product, day)
            time.sleep(PAUSE_SECONDS)
            if content is None:
                counts[product]["missing"] += 1
                missing_log.append(f"{product},{day.isoformat()}")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(content)
            counts[product]["downloaded"] += 1
        print(f"{day.isoformat()} done", end="\r")
    print()
    for product, c in counts.items():
        print(f"{product} ({PRODUCTS[product]}): {c}")
    if missing_log:
        log = RAW_DIR / "missing.csv"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:
            f.write("\n".join(missing_log) + "\n")
        print(f"{len(missing_log)} days had no report (mostly public holidays). Listed in {log}")


def probe(years_back: int = 12) -> None:
    """Try one week per quarter going backwards to find the oldest options report still online."""
    session = requests.Session()
    today = date.today()
    oldest = None
    for quarter in range(years_back * 4):
        target = today - timedelta(days=91 * quarter)
        found = None
        for day in trading_days(target - timedelta(days=6), target):
            if fetch(session, "hsio", day) is not None:
                found = day
                break
            time.sleep(PAUSE_SECONDS)
        print(f"around {target.isoformat()}: {'available' if found else 'not found'}")
        if found:
            oldest = found
        elif oldest is not None:
            break  # reports stop here, no need to keep going back
    print(f"\nOldest options report found: {oldest.isoformat() if oldest else 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("probe")
    dl = sub.add_parser("download")
    dl.add_argument("--start", required=True, type=date.fromisoformat)
    dl.add_argument("--end", default=date.today().isoformat(), type=date.fromisoformat)
    dl.add_argument("--products", nargs="+", default=list(PRODUCTS), choices=list(PRODUCTS))
    args = parser.parse_args()
    if args.command == "probe":
        probe()
    else:
        download(args.start, args.end, args.products)


if __name__ == "__main__":
    main()
