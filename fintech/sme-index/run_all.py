"""Run the full Shift SME Index signal pipeline: python run_all.py"""
import json

import pandas as pd

from smeindex import config as C
from smeindex import stage1_data, stage2_calendar, stage3_sampling, stage4_trend, stage5_abs


def main() -> dict:
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    summary = {}

    summary["1_data"] = stage1_data.run()
    panel = pd.read_csv(C.PROCESSED / "index_panel.csv", index_col=0, parse_dates=True)
    abs_ = pd.read_csv(C.PROCESSED / "abs_series.csv", index_col=0, parse_dates=True)

    summary["2_calendar"] = stage2_calendar.run(panel)
    adjusted = pd.read_csv(C.PROCESSED / "index_calendar_adjusted.csv", index_col=0, parse_dates=True)
    assert adjusted.shape == panel.shape, "calendar stage changed the table shape"

    summary["3_sampling"] = stage3_sampling.run(panel)
    summary["4_trend"] = stage4_trend.run(panel, adjusted)
    trend = pd.read_csv(C.PROCESSED / "trend_national.csv", index_col=0, parse_dates=True)["trend"]

    summary["5_abs"] = stage5_abs.run(panel, adjusted, trend, abs_)

    from smeindex import stage6_charts
    summary["6_charts"] = stage6_charts.run(summary)

    (C.OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    from smeindex import stage7_export
    summary["7_export"] = stage7_export.run()

    from smeindex import stage8_site
    summary["8_site"] = stage8_site.run()
    (C.OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, default=str))
