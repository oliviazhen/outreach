"""Load the Clean Energy Regulator battery files and reshape them to one row per postcode per month."""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

FILES = {
    "inst": "sgu-battery-installations-2011-to-present-and-totals.csv",
    "kwh": "sgu-battery-capacity-2011-to-present-and-totals.csv",
    "stc": "sres-postcode-data-small-scale-technology-certificates-2025-to-present-and-totals.csv",
}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
STATES = ["NSW", "VIC", "QLD", "SA", "WA", "ACT", "TAS", "NT"]


def state_of(postcode: str) -> str:
    """Map an Australian postcode to its state or territory."""
    p = int(postcode)
    if 200 <= p <= 299 or 2600 <= p <= 2618 or 2900 <= p <= 2920:
        return "ACT"
    if 800 <= p <= 999:
        return "NT"
    if 1000 <= p <= 2999:
        return "NSW"
    if 3000 <= p <= 3999 or 8000 <= p <= 8999:
        return "VIC"
    if 4000 <= p <= 4999 or 9000 <= p <= 9999:
        return "QLD"
    if 5000 <= p <= 5999:
        return "SA"
    if 6000 <= p <= 6999:
        return "WA"
    if 7000 <= p <= 7999:
        return "TAS"
    return "OTHER"


def _read_one(path: Path, name: str) -> pd.DataFrame:
    d = pd.read_csv(path, dtype=str)
    d = d.loc[:, ~d.columns.str.startswith("Unnamed")]
    pc = d.columns[0]
    d = d[d[pc].str.strip().str.match(r"^\d+$", na=False)]
    month_cols = [c for c in d.columns if c[:3] in MONTHS]
    m = d.melt(id_vars=pc, value_vars=month_cols, var_name="col", value_name=name)
    m[name] = pd.to_numeric(m[name].str.replace(",", ""), errors="coerce").fillna(0)
    m["month"] = pd.to_datetime(m["col"].str[:8], format="%b %Y")
    m["postcode"] = m[pc].str.strip().str.zfill(4)
    return m[["postcode", "month", name]].set_index(["postcode", "month"])


def load_postcodes(raw_dir: Path = RAW) -> pd.DataFrame:
    """One row per postcode and month: installs, usable kWh and certificates (STCs)."""
    parts = [_read_one(raw_dir / f, k) for k, f in FILES.items()]
    df = pd.concat(parts, axis=1).fillna(0).reset_index()
    df["state"] = df["postcode"].map(state_of)
    return df


def monthly_by_state(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly totals by state, plus an 'AUS' national row."""
    g = df.groupby(["state", "month"])[["inst", "kwh", "stc"]].sum().reset_index()
    nat = df.groupby("month")[["inst", "kwh", "stc"]].sum().reset_index()
    nat["state"] = "AUS"
    out = pd.concat([g, nat], ignore_index=True)
    out["mwh"] = out["kwh"] / 1000
    out["avg_kwh"] = out["kwh"] / out["inst"]
    out["stc_per_kwh"] = out["stc"] / out["kwh"]
    return out.sort_values(["state", "month"]).reset_index(drop=True)
