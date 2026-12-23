"""
Step 6: the ASX pre-open sheet, what a trader reads before the 10 am open.

Fits the direction model (step 3) and the size models (step 4) on every day
known so far, then reads last night's US and currency moves and prints:

    1. expected direction and size of today's ASX move, and whether it's a strong call
    2. expected volatility today, and as a multiple of the ASX VIX
    3. vol adjustment: vol points last night's news adds, with a normal / caution / alert flag

followed by the last five mornings: what the sheet said and what happened.

Default: the sheet for the next ASX trading day after the data ends.
Try your own overnight moves (in %):
    python 6_sheet.py --sp -2.5 --vix 25 --aud -1.0

Input  : data_clean/asx_overnight.csv (step 2), outputs from steps 3-4
Output : outputs/asx_sheet.csv

This is the tool a trader would actually read each morning - it brings the direction (step 3)
and the size of the move (step 4) together into one sheet using last night's US and currency moves
The models are refit on every day known so far, so the sheet always uses the full history
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def _step(file: str):
    """Import a numbered step file (Python can't import names starting with a digit)."""
    spec = importlib.util.spec_from_file_location(file.split(".")[0][2:], file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


overnight = _step("2_overnight.py")
direction = _step("3_direction.py")
magnitude = _step("4_magnitude.py")

OUT = Path("outputs")
ANNUAL = 252


def next_trading_day(last: pd.Timestamp) -> pd.Timestamp:
    """Next weekday after the last day in the data (ASX public holidays not handled)."""
    # e.g. the data ends Friday 18 Dec, so the sheet is for Monday 21 Dec
    return last + pd.offsets.BDay(1)


def morning_row(x: pd.DataFrame, day: pd.Timestamp, moves: dict | None) -> pd.DataFrame:
    """Inputs known before the open on `day`: history up to yesterday + overnight moves."""
    _, prices = overnight.load()
    # Same alignment as step 2: the last US close dated before today vs before the previous ASX day
    if moves is None:                       # read last night's moves from the data
        days = pd.DatetimeIndex([x.index[-1], day])
        mv = overnight.overnight_moves(days, prices).iloc[-1]
        moves = {k: float(mv[k]) for k in ["dsp", "dvix", "daud"]}
        us_date = mv["us_date"]
    else:                                   # user's own moves, in % -> log
        moves = {k: float(np.log1p(v / 100)) for k, v in moves.items()}
        us_date = pd.NaT
    # History inputs as in step 4: how volatile the ASX was yesterday, last week and last month
    r2 = (100 * x["ret"]) ** 2 * ANNUAL     # every known day's variance
    row = pd.DataFrame({
        **moves,
        "rv_d": np.sqrt(r2.iloc[-1]),
        "rv_w": np.sqrt(r2.iloc[-5:].mean()),
        "rv_m": np.sqrt(r2.iloc[-22:].mean()),
        "iv": x["vix"].iloc[-1],            # last close: known before the open
    }, index=pd.DatetimeIndex([day]))
    row["us_date"] = us_date
    return row


def sheet(day: pd.Timestamp | None = None, moves: dict | None = None) -> dict:
    x = magnitude.load()                    # all known days, with history inputs
    day = next_trading_day(x.index[-1]) if day is None else day
    row = morning_row(x, day, moves)

    # Direction: fit on all known days (expanding window up to yesterday), then plug in last night's moves
    d = direction.load()
    b = direction.fit(d[direction.FULL].to_numpy(), d["ret"].to_numpy())
    exp_ret = float((b[0] + (100 * row[direction.FULL].to_numpy()) @ b[1:])[0])

    # Size: base and overnight models, flag cut-offs from all known days
    # The vol adjustment is how many vol points last night's news adds on top of the usual forecast
    # Caution = top 10% of past adjustments, alert = top 3%
    y = np.log(x["target_var"].clip(lower=magnitude.FLOOR)).to_numpy()
    Xb, Xo = magnitude.features(x, False), magnitude.features(x, True)
    bb, sb = magnitude.fit(Xb, y)
    bo, so = magnitude.fit(Xo, y)
    adj_all = magnitude.vol(Xo, bo, so) - magnitude.vol(Xb, bb, sb)
    vol_b = float(magnitude.vol(magnitude.features(row, False), bb, sb)[0])
    vol_o = float(magnitude.vol(magnitude.features(row, True), bo, so)[0])
    adj = vol_o - vol_b
    cut_c, cut_a = np.quantile(adj_all, magnitude.CAUTION), np.quantile(adj_all, magnitude.ALERT)
    flag = "ALERT" if adj >= cut_a else "CAUTION" if adj >= cut_c else "normal"

    iv = float(row["iv"].iloc[0])
    return {"date": day.date(), "us_session": row["us_date"].iloc[0],
            "sp_pct": 100 * np.expm1(row["dsp"].iloc[0]),
            "vix_pct": 100 * np.expm1(row["dvix"].iloc[0]),
            "aud_pct": 100 * np.expm1(row["daud"].iloc[0]),
            "asx_vix": iv,
            "exp_move_pct": exp_ret,
            "strong_call": abs(exp_ret) > direction.STRONG,
            "exp_vol": vol_o,
            "exp_move_x_vix": vol_o / iv,
            "exp_day_range_pct": vol_o / np.sqrt(ANNUAL),
            "vol_adj": adj, "flag": flag}


def recent(n: int = 5) -> pd.DataFrame:
    """What the walk-forward sheet said on the last n mornings, and what happened."""
    # Shows the sheet's track record - each of these was predicted only from data before that morning
    d = pd.read_csv(OUT / "asx_direction.csv", parse_dates=["date"], index_col="date")
    m = pd.read_csv(OUT / "asx_magnitude.csv", parse_dates=["date"], index_col="date")
    r = d[["pred", "actual"]].join(m[["flag", "exp_move_x", "actual_move_x"]]).tail(n)
    r.columns = ["expected %", "actual %", "flag", "expected size (x VIX)", "actual size (x VIX)"]
    return r


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sp", type=float, help="overnight S&P 500 move, %")
    p.add_argument("--vix", type=float, help="overnight US VIX move, %")
    p.add_argument("--aud", type=float, help="overnight AUD/USD move, %")
    a = p.parse_args()
    # With no inputs the sheet reads last night's moves from the data; with inputs you can test any scenario
    manual = None if a.sp is None else {"dsp": a.sp, "dvix": a.vix or 0.0, "daud": a.aud or 0.0}

    s = sheet(moves=manual)
    src = "your inputs" if manual else f"US session of {s['us_session']:%a %d %b %Y}"
    arrow = "UP" if s["exp_move_pct"] > 0 else "DOWN"
    print(f"\nASX 200 PRE-OPEN SHEET  ·  {s['date']:%a %d %b %Y}  ·  overnight from {src}")
    print("-" * 72)
    print(f"Overnight     S&P 500 {s['sp_pct']:+.2f}%   US VIX {s['vix_pct']:+.1f}%   AUD/USD {s['aud_pct']:+.2f}%")
    print(f"Direction     {arrow} {s['exp_move_pct']:+.2f}%   "
          f"{'STRONG CALL (right 84% of the time since 2016)' if s['strong_call'] else 'weak call'}")
    print(f"Size          expected vol {s['exp_vol']:.1f} vs ASX VIX {s['asx_vix']:.1f}  "
          f"= {s['exp_move_x_vix']:.2f}x   (typical day's move ±{s['exp_day_range_pct']:.2f}%)")
    print(f"Vol flag      {s['flag']}   (overnight news adds {s['vol_adj']:+.2f} vol pts)")
    print("-" * 72)
    print("Last five mornings: what the sheet said, and what happened")
    r = recent()
    fmt = {c: (lambda v: f"{v:+.2f}") if "%" in c else (lambda v: f"{v:.2f}x") for c in r.columns if c != "flag"}
    print(r.to_string(formatters=fmt))

    OUT.mkdir(exist_ok=True)
    pd.DataFrame([s]).to_csv(OUT / "asx_sheet.csv", index=False)


if __name__ == "__main__":
    main()
