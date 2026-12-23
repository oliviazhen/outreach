from datetime import date
from pathlib import Path

import parse_hkex as p

FIX = Path(__file__).parent / "fixtures"


def test_options_parse_known_row():
    df = p.parse_options(FIX / "hsio261210.htm")
    row = df[(df.contract_month == date(2026, 12, 1)) & (df.strike == 22400) & (df.cp == "C")].iloc[0]
    assert row.date == date(2026, 12, 10)
    assert (row.close, row.iv, row.volume, row.open_interest, row.oi_change) == (338, 16, 63, 163, -17)
    assert (row.ah_open, row.ah_volume, row.close_change) == (388, 5, -56)


def test_options_cover_all_months_and_skip_top10():
    df = p.parse_options(FIX / "hsio261210.htm")
    assert df.contract_month.nunique() == 13
    assert set(df.cp) == {"C", "P"}
    assert len(df) == 2052
    assert df.duplicated(["contract_month", "strike", "cp"]).sum() == 0


def test_futures_parse_with_commas():
    df = p.parse_futures(FIX / "hsif261210.htm")
    dec = df[df.contract_month == date(2026, 12, 1)].iloc[0]
    assert (dec.settle, dec.settle_change, dec.volume, dec.open_interest) == (22400, -58, 64866, 123120)
    assert len(df) == 13  # calendar spread rows are excluded


def test_expired_rows_are_skipped(tmp_path):
    f = tmp_path / "hsif251031.htm"
    f.write_text("<PRE>\nOCT-25              E              X             |   P              I              R              E   |             D                      0    -13,342\n"
                 "NOV-25   26,329  26,335  26,106  26,256  15,679  |  26,351  26,353  25,876  83,169   25,907     -421  |   27,470   25,005   98,848   120,363     +3,396\n</PRE>")
    df = p.parse_futures(f)
    assert len(df) == 1 and df.iloc[0].settle == 25907
