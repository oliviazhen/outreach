"""Load the monthly price files, keep the two reference nodes, and build a clean half-hourly table.

The Electricity Authority has used different column names over the years, so columns are
matched by meaning (date, trading period, node, price) rather than by exact name.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

COLUMN_HINTS = {
    "date": ["tradingdate", "trading_date", "date"],
    "period": ["tradingperiod", "trading_period", "period", "tp"],
    "node": ["pointofconnection", "point_of_connection", "poc", "node", "gip_gxp", "gxp"],
    "price": ["dollarspermegawatthour", "price", "dollars_per_mwh", "finalprice"],
}


def _match_columns(columns: list[str]) -> dict[str, str]:
    """Map each needed field to a column in the file, or raise a clear error."""
    lookup = {c.strip().lower().replace(" ", ""): c for c in columns}
    found = {}
    for field, hints in COLUMN_HINTS.items():
        for hint in hints:
            if hint in lookup:
                found[field] = lookup[hint]
                break
        else:
            for key, original in lookup.items():
                if any(h in key for h in hints):
                    found[field] = original
                    break
    missing = [f for f in COLUMN_HINTS if f not in found]
    if missing:
        raise ValueError(
            f"Could not find columns for {missing}. File columns are {columns}. "
            "Add the right name to COLUMN_HINTS in load.py."
        )
    return found


def _parse_dates(s: pd.Series) -> pd.Series:
    """ISO dates (2026-12-01) are read as-is. Slashed dates are read day-first, the NZ convention."""
    s = s.str.strip().str.slice(0, 10)
    if s.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.5:
        return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def read_month(path: Path, nodes: tuple[str, ...]) -> pd.DataFrame:
    """Read one monthly file and keep only the requested nodes."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    cols = _match_columns(header)
    df = pd.read_csv(path, usecols=list(cols.values()), dtype=str)
    df = df.rename(columns={v: k for k, v in cols.items()})
    df["node"] = df["node"].str.strip()
    df = df[df["node"].isin(nodes)].copy()
    df["date"] = _parse_dates(df["date"])
    df["period"] = pd.to_numeric(df["period"], errors="coerce").astype("Int64")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df.dropna(subset=["date", "period", "price"])


def _file_priority(path: Path) -> tuple[int, str]:
    """Sort order for loading: incomplete monthly first, daily next, complete monthly last
    (so the most reliable copy wins when duplicates are dropped with keep='last')."""
    name = path.name
    if "_incomplete" in name:
        rank = 0
    elif len(name.split("_")[0]) == 8:  # YYYYMMDD daily file
        rank = 1
    else:
        rank = 2
    return rank, name


def build_halfhourly(raw_dir: Path = config.RAW_DIR, start: str | None = None) -> pd.DataFrame:
    """Combine all monthly files into one wide table: one row per date and trading period.

    Columns: date, period, ota, ben, gap (Otahuhu minus Benmore), rtp (after real-time pricing began).
    """

    files = sorted(raw_dir.glob("*_FinalEnergyPrices*.csv"), key=_file_priority)
    
    if not files:
        raise FileNotFoundError(f"No price files in {raw_dir}. Run the download step first.")
    parts = [read_month(f, (config.NORTH, config.SOUTH)) for f in files]
    long = pd.concat(parts, ignore_index=True)
    long = long.drop_duplicates(subset=["date", "period", "node"], keep="last")

    wide = long.pivot_table(index=["date", "period"], columns="node", values="price", aggfunc="mean")
    wide = wide.rename(columns={config.NORTH: "ota", config.SOUTH: "ben"}).reset_index()
    wide.columns.name = None
    wide = wide.dropna(subset=["ota", "ben"])
    if start:
        wide = wide[wide["date"] >= pd.Timestamp(start)]

    wide["gap"] = wide["ota"] - wide["ben"]
    wide["rtp"] = wide["date"] >= pd.Timestamp(config.RTP_START)
    # Trading period 1 starts at midnight. On daylight-saving days there are 46 or 50 periods,
    # so clock time is approximate on those two days a year.
    wide["hour"] = ((wide["period"].astype(int) - 1) // 2).clip(upper=23)
    wide["month"] = wide["date"].dt.month
    return wide.sort_values(["date", "period"]).reset_index(drop=True)


def daily_table(hh: pd.DataFrame) -> pd.DataFrame:
    """Daily averages, ranges and gap statistics from the half-hourly table."""
    g = hh.groupby("date")
    daily = pd.DataFrame({
        "ota": g["ota"].mean(),
        "ben": g["ben"].mean(),
        "ota_max": g["ota"].max(),
        "ben_max": g["ben"].max(),
        "gap_mean": g["gap"].mean(),
        "gap_abs_max": g["gap"].apply(lambda s: s.abs().max()),
        "periods": g["period"].count(),
    })
    daily["max_avg"] = daily[["ota", "ben"]].max(axis=1)
    daily["log_price"] = np.log(daily["max_avg"].clip(lower=1.0))
    return daily


def save_clean(hh: pd.DataFrame) -> Path:
    config.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    path = config.CLEAN_DIR / "ota_ben_halfhourly.csv"
    hh.to_csv(path, index=False)
    return path


def load_clean() -> pd.DataFrame:
    path = config.CLEAN_DIR / "ota_ben_halfhourly.csv"
    hh = pd.read_csv(path, parse_dates=["date"])
    return hh
