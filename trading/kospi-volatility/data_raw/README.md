# Raw data

The pipeline reads five daily price files, all downloaded from Investing.com
(Historical Data tab, daily). They are not included in this repository because
Investing.com's terms don't allow redistribution.

| File | Investing.com page | Range used |
| --- | --- | --- |
| `kospi200_2003_2026.csv` | KOSPI 200 (KS200) | Jan 2003 – Dec 2026 |
| `vkospi_2013_2026.csv` | KOSPI Volatility (KSVKOSPI) | Aug 2013 – Dec 2026 (earliest available) |
| `vix_2013_2026.csv` | CBOE Volatility Index (VIX) | Jan 2013 – Dec 2026 |
| `sp500_2013_2026.csv` | S&P 500 | Jan 2013 – Dec 2026 |
| `usdkrw_2013_2026.csv` | USD/KRW | Jan 2013 – Dec 2026 |

Each file needs a `Date` column in `YYYY-MM-DD` form and a `Price` column (the daily close).
The KOSPI 200 file also needs `Open`, which the pre-open sheet uses for the overnight gap.

Notes from collecting them:
- Investing.com exports at most 5,000 rows per download, so long ranges come in two parts.
- Its date format follows your account settings (it came out as both 12/18/2026 and
  18/12/2026). Check before saving; the pipeline expects `YYYY-MM-DD`.
