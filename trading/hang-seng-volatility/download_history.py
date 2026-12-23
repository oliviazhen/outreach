"""Download the long-history series for the project.

  1. Hang Seng Index daily closes (for realised volatility)  -> data/raw/hsi_index.csv
  2. VHSI, the Hang Seng's 30-day implied volatility index   -> data/raw/vhsi.csv

Usage
  python download_history.py
      Downloads the Hang Seng Index and tries to download VHSI automatically.
  python download_history.py --vhsi-file ~/Downloads/"HSI Volatility Historical Data.csv"
      Uses a VHSI file you exported from Investing.com instead, and tidies it into data/raw/vhsi.csv.
"""

import argparse
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
START = "2001-01-01"   # matches the start of the VHSI history
VHSI_TICKERS = ["^VHSI", "VHSI.HK"]  # Yahoo's coverage of VHSI is patchy, so several names are tried


def yahoo_history(ticker: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start=start, auto_adjust=False, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance versions add the ticker as a column level
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower).reset_index().rename(columns={"Date": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df[["date", "open", "high", "low", "close"]]


def download_hsi() -> None:
    df = yahoo_history("^HSI", START)
    if df.empty:
        print("Hang Seng Index: no data returned. Check your internet connection and try again.")
        return
    out = RAW_DIR / "hsi_index.csv"
    df.to_csv(out, index=False)
    print(f"Hang Seng Index: {len(df):,} days, {df['date'].min()} to {df['date'].max()} -> {out}")


def tidy_investing_csv(path: Path) -> pd.DataFrame:
    """Turn an Investing.com 'Historical Data' export into date, open, high, low, close."""
    raw = pd.read_csv(path, thousands=",")
    raw.columns = [c.strip().strip('"').lower() for c in raw.columns]
    rename = {"price": "close", "open": "open", "high": "high", "low": "low", "date": "date"}
    df = raw[[c for c in rename if c in raw.columns]].rename(columns=rename)
    sample = str(df["date"].iloc[0])
    dayfirst = "." in sample or (sample[:2].isdigit() and int(sample[:2]) > 12)
    df["date"] = pd.to_datetime(df["date"], dayfirst=dayfirst).dt.date
    for col in ["open", "high", "low", "close"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    cols = ["date"] + [c for c in ["open", "high", "low", "close"] if c in df]
    return df[cols].dropna(subset=["close"]).sort_values("date").reset_index(drop=True)


def download_vhsi(vhsi_file: Path | None) -> None:
    out = RAW_DIR / "vhsi.csv"
    if vhsi_file is not None:
        df = tidy_investing_csv(vhsi_file.expanduser())
        source = vhsi_file.name
    else:
        df, source = pd.DataFrame(), ""
        for ticker in VHSI_TICKERS:
            try:
                df = yahoo_history(ticker, START)
            except Exception:
                df = pd.DataFrame()
            if not df.empty:
                source = f"Yahoo Finance ({ticker})"
                break
    if df.empty:
        print(
            "VHSI: could not download automatically.\n"
            "  1. Go to Investing.com > HSI Volatility (VHSI) > Historical Data\n"
            "  2. Set the time frame to Daily and the dates as far back as it allows, then click Download\n"
            '  3. Run: python download_history.py --vhsi-file ~/Downloads/"HSI Volatility Historical Data.csv"'
        )
        return
    df.to_csv(out, index=False)
    print(f"VHSI: {len(df):,} days, {df['date'].min()} to {df['date'].max()} from {source} -> {out}")
    if len(df) < 1000:
        print("  Note: that is under four years of data. Export a longer date range if you can.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vhsi-file", type=Path, help="VHSI CSV exported from Investing.com")
    parser.add_argument("--skip-hsi", action="store_true", help="Only process VHSI")
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_hsi:
        download_hsi()
    download_vhsi(args.vhsi_file)


if __name__ == "__main__":
    main()
