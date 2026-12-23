"""Stage 1: load the extracted series, check them, and measure revisions."""
import pandas as pd

from . import config as C


def load_panel() -> pd.DataFrame:
    """All Index series (Nov 2026 vintage) in one monthly table."""
    frames = [pd.read_csv(C.RAW_FILES[k], parse_dates=["date"]).set_index("date")
              for k in ("size", "states", "industries")]
    panel = pd.concat(frames, axis=1, sort=False)
    panel.index = panel.index.to_period("M").to_timestamp("M")
    return panel


def load_abs() -> pd.DataFrame:
    abs_ = pd.read_csv(C.RAW_FILES["abs"], parse_dates=["date"]).set_index("date")
    abs_.index = abs_.index.to_period("M").to_timestamp("M")
    return abs_


def check_panel(panel: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty list = all good)."""
    problems = []
    expected = pd.date_range(panel.index.min(), panel.index.max(), freq="ME")
    if not panel.index.equals(expected):
        problems.append("months missing or out of order")
    if panel.isna().any().any():
        problems.append(f"missing values in {panel.columns[panel.isna().any()].tolist()}")
    if ((panel < 0) | (panel > 100)).any().any():
        problems.append("values outside 0-100")
    for (col, date), val in C.KNOWN_VALUES.items():
        got = panel.loc[date, col]
        if abs(got - val) > 1e-6:
            problems.append(f"{col} {date}: got {got}, expected {val}")
    return problems


def revisions(panel: pd.DataFrame, abs_: pd.DataFrame) -> pd.DataFrame:
    """National Index in the Sep 2026 vintage vs the Nov 2026 vintage."""
    rev = pd.DataFrame({"sep_vintage": abs_["index_sep2026_vintage"],
                        "nov_vintage": panel["national"]}).dropna()
    rev["revision"] = rev.nov_vintage - rev.sep_vintage
    return rev


def run() -> dict:
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    panel, abs_ = load_panel(), load_abs()
    problems = check_panel(panel)
    if problems:
        raise ValueError("Stage 1 checks failed: " + "; ".join(problems))
    rev = revisions(panel, abs_)
    panel.to_csv(C.PROCESSED / "index_panel.csv")
    abs_.to_csv(C.PROCESSED / "abs_series.csv")
    rev.to_csv(C.PROCESSED / "revisions.csv")
    return {
        "months": len(panel), "start": str(panel.index.min().date()),
        "end": str(panel.index.max().date()), "series": panel.shape[1],
        "revision_mean_abs": round(rev.revision.abs().mean(), 3),
        "revision_max_abs": round(rev.revision.abs().max(), 3),
    }
