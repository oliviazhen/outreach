"""Download the Electricity Authority's final price files.

Each monthly file is about 10 MB and holds every node, so the full 2009-2026 history is
roughly 2 GB. Files already on disk are skipped, so the download can be resumed.

Some months aren't finalised in the monthly folder. December 2025, for example, is a
'..._incomplete.csv' monthly file plus daily files for the remaining days. When the normal
monthly file isn't there, this module fetches the incomplete file and every daily file it
can find for that month. The loader combines them.
"""

import time
from pathlib import Path

import pandas as pd
import requests

from . import config


def month_list(start: str, end: str) -> list[str]:
    """Months from start to end inclusive, as 'YYYYMM' strings."""
    months = pd.period_range(start=start, end=end, freq="M")
    return [m.strftime("%Y%m") for m in months]


def _fetch(url: str, target: Path, session: requests.Session, retries: int = 3) -> bool:
    """Download url to target. Returns False if the server says the file doesn't exist."""
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=120, stream=True)
            if resp.status_code == 404:
                return False
            resp.raise_for_status()
            tmp = target.with_suffix(".part")
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
            tmp.rename(target)
            return True
        except requests.RequestException as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed to download {url}: {exc}") from exc
            time.sleep(2 * attempt)
    return False


def _have(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def download_month(yyyymm: str, session: requests.Session) -> str:
    """Download one month. Returns 'ok', 'skipped', 'patched' (incomplete + daily files) or 'missing'."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    monthly = config.RAW_DIR / f"{yyyymm}_FinalEnergyPrices.csv"
    if _have(monthly):
        return "skipped"
    if _fetch(config.BASE_URL.format(yyyymm=yyyymm), monthly, session):
        return "ok"

    # Fallback: incomplete monthly file plus daily files.
    got_any = False
    incomplete = config.RAW_DIR / f"{yyyymm}_FinalEnergyPrices_incomplete.csv"
    if _have(incomplete) or _fetch(config.INCOMPLETE_URL.format(yyyymm=yyyymm), incomplete, session):
        got_any = True
    days = pd.date_range(f"{yyyymm[:4]}-{yyyymm[4:]}-01", periods=1, freq="MS")[0]
    for day in pd.date_range(days, days + pd.offsets.MonthEnd(0), freq="D"):
        stamp = day.strftime("%Y%m%d")
        daily = config.RAW_DIR / f"{stamp}_FinalEnergyPrices.csv"
        if _have(daily) or _fetch(config.DAILY_URL.format(yyyymmdd=stamp), daily, session):
            got_any = True
    return "patched" if got_any else "missing"


def download_range(start: str, end: str) -> dict[str, list[str]]:
    """Download every month in a range and report what happened."""
    result = {"ok": [], "skipped": [], "patched": [], "missing": []}
    with requests.Session() as session:
        for yyyymm in month_list(start, end):
            status = download_month(yyyymm, session)
            result[status].append(yyyymm)
            print(f"{yyyymm}: {status}")
    return result