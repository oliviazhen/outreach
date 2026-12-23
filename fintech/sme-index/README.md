# How much of each month's move is real?

An independent analysis of the [Shift SME Economy Index](https://www.shift.com.au/sme-economy-index/),
using only the data and method Shift publishes. It separates each monthly reading into
three parts: the calendar, sampling error, and real change.

> Independent work. Not produced, reviewed or endorsed by Shift.

## Main findings

- **The weekday mix moves the Index.** Shift counts a business as growing when its revenue
  rises more than 2% on the month before, so a month with more weekdays than the last lifts
  the Index on its own. Shift's seasonal adjustment removes each calendar month's average
  pattern, but not the number of weekdays, which changes from year to year.
- **The effect is large and holds out of sample.** The 3-month change in weekdays explains
  32% of the national Index in sample (HAC t = 11.6) and 30% when each month from 2023 is
  forecast using only earlier months (Diebold-Mariano p = 0.014); 49% from 2023 onwards.
- **It drives most monthly moves.** Of the variance in published monthly changes, 74.5%
  is calendar, about 3% sampling error, and about 22% everything else, including real change.
  Removing the calendar halves the typical monthly move (SD 1.81 to 0.91 points).
- **It can flip a month's direction.** November 2026: published +1.27 points; calendar-adjusted
  -0.71.
- **Adjusting tightens the link to official data.** Same-month correlation with ABS
  discretionary household spending (Shift's own comparison) rises from 0.50 to 0.64, and from
  0.34 to 0.52 from 2023 onwards.
- **Sampling error is small nationally**: about +/-0.8 points on a reading and +/-0.65 on a
  monthly change, under stated assumptions.

## Interactive page

**[oliviazhen.github.io/smeindex](https://oliviazhen.github.io/smeindex/)**: the national Index with and without the calendar effect, sampling error bands, month-by-month moves and every segment's latest reading. Built by `run_all.py` into `docs/` and served with GitHub Pages.

## Charts

![Published and calendar-adjusted Index](outputs/fig1_national_signal.png)

![The calendar drives most monthly moves](outputs/fig2_noise_decomposition.png)

![Every segment, latest month](outputs/fig3_segments_latest.png)

![Removing the calendar tightens the link to ABS spending](outputs/fig4_abs_correlation.png)

Charts use the colours and type of the Shift SME Index website (Poppins is bundled in `assets/fonts` under the SIL Open Font Licence).

## Run it

```bash
pip install -r requirements.txt
python run_all.py          # about 30 seconds; writes data/processed/ and outputs/
python -m pytest           # 8 tests
```

## Pipeline

| Stage | File | What it does |
|---|---|---|
| 1 | `stage1_data.py` | Load the extracted series, check them against values printed by Shift, measure revisions between releases |
| 2 | `stage2_calendar.py` | Regress the Index on the 3-month change in weekdays and calendar days; choose the definition out of sample; remove the effect from each series |
| 3 | `stage3_sampling.py` | Sampling error implied by Shift's formula (net balance of growing minus shrinking, 3-month average), with a sensitivity grid |
| 4 | `stage4_trend.py` | State-space model of the trend observed through the 3-month average (Kalman smoother). **Provisional:** it over-smooths; see below |
| 5 | `stage5_abs.py` | Correlation at leads and lags with Shift's two ABS comparison series |
| 6 | `stage6_charts.py` | Charts in `outputs/`, styled to match the Shift SME Index website |
| 7 | `stage7_export.py` | JSON data for the interactive page |
| 8 | `stage8_site.py` | Builds the interactive page in `docs/` from `site/template.html` |

Assumptions Shift does not publish (segment sample sizes, share of businesses within
+/-2%, design effect from reweighting) are set once in `smeindex/config.py`, marked ASSUMED.

## Method notes

- **Sampling error.** One month's variance is `2500 x deff x [(1 - share flat) - net^2] / n`,
  with `net = (reading - 50) / 50`. The 3-month average divides it by 3 for the level, and a
  published monthly change equals (this month - the month three back) / 3.
- **Scale.** Shift describes a 0 to 100 scale with 50 neutral; this matches
  `50 + net balance / 2` (to be confirmed with Shift).
- **Public holidays.** Counting them as non-trading days weakens the fit, likely because the
  calendar-month factors already absorb fixed holidays.

## Data

`data/raw/` holds the chart data published on shift.com.au (November 2026 release, extracted
17 December 2026), plus the ABS series as shown on Shift's methodology page. The data belongs
to Shift. `scripts/extract_shift_data.js` re-extracts it from the live pages: paste it into the
browser console on the report or methodology page.

## Limitations and next steps

- The trend model's level variance is estimated too small (it reaches zero for most segments),
  so the trend is too smooth. Next: a mean-reverting level, smoothness chosen out of sample,
  and the calendar regression inside the state-space model.
- The calendar adjustment is estimated on the full sample before the ABS comparison.
- Segment sample sizes are assumed; Shift's actual counts would give real segment error bands.
- ABS series are Shift's transformed versions; raw ABS data would allow matched smoothing.
