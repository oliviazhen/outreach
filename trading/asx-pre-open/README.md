# ASX 200 pre-open sheet

**Interactive results page: https://oliviazhen.github.io/expo/**

**What does last night's US session mean for this morning's ASX?**

Before the ASX opens at 10 am Sydney time, the US has already traded through the night.
This project turns last night's S&P 500, US VIX and AUD/USD moves into a one-page
pre-open sheet for an ASX options desk:

1. **Direction:** which way the ASX 200 should move today, and whether it's a strong call
2. **Size:** how big today's move should be, compared with what the ASX VIX priced
3. **Vol flag:** how many vol points last night's news adds, flagged *normal*, *caution* or *alert*

Everything is tested walk-forward on 2016–2026: each morning's call uses only data
known before that morning.

## Results (Feb 2016 – Dec 2026, about 2,750 mornings)

**Direction**

| Model | Right, all days | Right, strong calls (>0.5%) | Strong calls | Out-of-sample R² |
| --- | --- | --- | --- | --- |
| Overnight (S&P, VIX, AUD) | **66.7%** | **83.9%** | 12.9% of days | **9.4%** |
| S&P only | 66.6% | 83.1% | 10.9% of days | 6.8% |
| Always "up" | 54.6% | – | – | – |

**Size of the move** (1.00x = the ASX moved exactly as the VIX priced)

| Flag | Share of days | Expected | Actual |
| --- | --- | --- | --- |
| Normal | 87% | 0.80x | 0.80x |
| Caution | 8% | 1.18x | 1.16x |
| Alert | 4% | 3.00x | **1.93x** |

Adding overnight news cuts the variance forecast error (QLIKE) by 8% against ASX history + VIX alone.
Alerts reliably pick rough days, but overstate how rough: treat the alert-day size as an upper estimate.

**For an option seller** (short at-the-money ASX 200 options, hedged daily)

| Warning rule | Share of days | Share of the seller's losses |
| --- | --- | --- |
| **Alert** | 4% | **34%** (8x random) |
| Caution or alert | 13% | 51% |
| US VIX up >14% overnight (simple rule) | 5% | 24% |

Selling at the ASX VIX roughly broke even over 2016–2026; alert mornings held a third of the losses.

## This morning's sheet

```
$ python 6_sheet.py
ASX 200 PRE-OPEN SHEET  ·  Mon 21 Dec 2026  ·  overnight from US session of Fri 18 Dec 2026
Overnight     S&P 500 +1.46%   US VIX -14.7%   AUD/USD +0.19%
Direction     UP +0.67%   STRONG CALL (right 84% of the time since 2016)
Size          expected vol 11.5 vs ASX VIX 11.2  = 1.03x   (typical day's move ±0.72%)
Vol flag      normal   (overnight news adds +1.15 vol pts)
```

Try any scenario: `python 6_sheet.py --sp -3 --vix 25 --aud -1.5`

## Pipeline

| Step | File | What it does |
| --- | --- | --- |
| 1 | `1_cleaning.py` | Loads the downloads; month-first dates; drops today's unfinished row; fixes one bad VIX value (12 Mar 2020) |
| 2 | `2_overnight.py` | Lines up each US session with the next ASX morning; adds up sessions over ASX holidays |
| 3 | `3_direction.py` | Linear regression of the ASX day on the overnight moves, walk-forward |
| 4 | `4_magnitude.py` | Log-variance models with and without overnight news; vol adjustment and flags |
| 5 | `5_backtest.py` | Share of a hedged option seller's losses on flagged mornings |
| 6 | `6_sheet.py` | The pre-open sheet for the next morning, plus the last five mornings' record |

```
pip install -r requirements.txt
python pipeline.py               # runs steps 1-6; each step checks itself
python -m pytest tests/checks.py -v   # 12 tests
python build_site.py             # rebuilds the results page, docs/index.html
```

Data (Investing.com) isn't included: see `data_raw/README.md`.

## Method notes

- **Timing:** the US closes at about 7–8 am Sydney time, before the 10 am ASX open, so every US close
  dated before an ASX day is known at its open. A test checks no same-day US close is ever used.
- **Walk-forward:** models are refitted every 21 trading days on all earlier days (expanding window from
  Jan 2013); the first prediction follows a 3-year training window.
- **The ASX index "open" isn't used.** On 94% of days it equals the previous close (shares open in
  alphabetical groups over the first 10 minutes), so the direction call is for the whole day, close to close.
- **Size forecasts** are made in log variance and converted back with Duan's smearing correction,
  which keeps them right on average.
- **Option seller's P&L:** (VIX² / 252 − (100 × return)²) / (2 × VIX), in vol points: the variance the VIX
  priced minus the variance that happened.
- **Flags:** caution and alert are the top 10% and 3% of past vol adjustments, set from training days only.
  Recent years have had more large overnight moves, so caution-or-alert fired on 13% of test days.

## Limits and next steps

- Daily data only: the sheet is a pre-open risk input, not an intraday strategy.
- No trading costs in the option seller's P&L.
- Next: ASX SPI 200 futures (which trade overnight) to measure the opening gap directly, and intraday data
  to see how much of the move happens in the first minutes.

*Independent student project using public data. Not investment advice.*
