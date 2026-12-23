"""Stage 2: turn HKEX daily reports into clean tables.

Usage
  python parse_hkex.py
      Parses every file in data/raw/hsio and data/raw/hsif and writes
      data/clean/options.csv.gz and data/clean/futures.csv.gz.

Options table (one row per option per day)
  date, contract_month, strike, cp,
  ah_open, ah_high, ah_low, ah_close, ah_volume          (after-hours session, previous evening)
  open, high, low, close, close_change, iv, volume       (day session; close is HKEX's official quotation price)
  contract_high, contract_low, total_volume, open_interest, oi_change   (combined)

Futures table (one row per contract month per day)
  date, contract_month, ah_open, ah_high, ah_low, ah_close, ah_volume,
  open, high, low, volume, settle, settle_change,
  contract_high, contract_low, total_volume, open_interest, oi_change
"""

import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")

ROW_START = re.compile(r"^([A-Z]{3}-\d{2})\s")  # e.g. "DEC-26 " starts every data row

OPTION_COLS = (
    ["ah_open", "ah_high", "ah_low", "ah_close", "ah_volume"],
    ["open", "high", "low", "close", "close_change", "iv", "volume"],
    ["contract_high", "contract_low", "total_volume", "open_interest", "oi_change"],
)
FUTURE_COLS = (
    ["ah_open", "ah_high", "ah_low", "ah_close", "ah_volume"],
    ["open", "high", "low", "volume", "settle", "settle_change"],
    ["contract_high", "contract_low", "total_volume", "open_interest", "oi_change"],
)


def report_date(path: Path) -> date:
    """The trading date comes from the file name, e.g. hsio261210.htm -> 2026-12-10."""
    return datetime.strptime(re.search(r"(\d{6})", path.name).group(1), "%y%m%d").date()


def contract_month(code: str) -> date:
    """'DEC-26' -> 2026-12-01."""
    return datetime.strptime(code, "%b-%y").date()


def to_number(token: str) -> float:
    return float(token.replace(",", "").replace("+", ""))


def report_lines(path: Path) -> list[str]:
    text = path.read_text(encoding="latin-1")
    start, end = text.find("<PRE>"), text.find("</PRE>")
    return text[start + 5 : end].splitlines() if start != -1 else text.splitlines()


def parse_sections(sections: list[str], names: tuple[list[str], ...]) -> dict | None:
    """Split each '|' section into numbers and name them. Returns None for rows like 'E X P I R E D'."""
    record = {}
    for section, cols in zip(sections, names):
        tokens = section.split()
        if len(tokens) != len(cols):
            return None
        try:
            record.update({c: to_number(t) for c, t in zip(cols, tokens)})
        except ValueError:
            return None
    return record


def parse_options(path: Path) -> pd.DataFrame:
    day, rows = report_date(path), []
    for line in report_lines(path):
        if not ROW_START.match(line) or line.count("|") != 2:
            continue  # skips headers, totals and the top-10 table (which starts with C/P)
        first, middle, last = line.split("|")
        head = first.split()
        if len(head) != 8 or head[2] not in ("C", "P"):
            continue
        record = parse_sections([" ".join(head[3:]), middle, last], OPTION_COLS)
        if record is None:
            continue
        rows.append({"date": day, "contract_month": contract_month(head[0]),
                     "strike": float(head[1]), "cp": head[2], **record})
    return pd.DataFrame(rows)


def parse_futures(path: Path) -> pd.DataFrame:
    day, rows = report_date(path), []
    for line in report_lines(path):
        if not ROW_START.match(line) or line.count("|") != 2:
            continue
        first, middle, last = line.split("|")
        head = first.split()
        record = parse_sections([" ".join(head[1:]), middle, last], FUTURE_COLS)
        if record is None:
            continue
        rows.append({"date": day, "contract_month": contract_month(head[0]), **record})
    return pd.DataFrame(rows)


def parse_all(product: str, parser) -> pd.DataFrame:
    files = sorted((RAW_DIR / product).glob(f"{product}*.htm"))
    frames, failed = [], []
    for i, path in enumerate(files, 1):
        df = parser(path)
        (frames if not df.empty else failed).append(df if not df.empty else path.name)
        print(f"{product}: {i}/{len(files)}", end="\r")
    print()
    if failed:
        print(f"  {len(failed)} files had no rows (check these): {failed[:5]}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for product, parser, name in [("hsio", parse_options, "options"), ("hsif", parse_futures, "futures")]:
        df = parse_all(product, parser)
        if df.empty:
            print(f"{name}: nothing parsed. Are the files in {RAW_DIR / product}?")
            continue
        out = CLEAN_DIR / f"{name}.csv.gz"
        df.to_csv(out, index=False)
        print(f"{name}: {len(df):,} rows, {df['date'].nunique()} days, "
              f"{df['date'].min()} to {df['date'].max()} -> {out}")


if __name__ == "__main__":
    main()
