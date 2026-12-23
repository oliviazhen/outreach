# Can you trust a cheap bond?

**When a model says an Australian government bond is mispriced, can three simple checks tell you whether to believe it?**

[Try the checks on real bonds](https://oliviazhen.github.io/outreach/investment-management/bond-mispricing/docs/) · [Read the paper (4 pages)](docs/report.pdf)

Daily yields on 85 Treasury Bonds, July 1992 to December 2026. Each gap of 2bp or more between a bond and the fitted curve
becomes a hedged trade held for three months. The checks were fixed on trades up to June 2012, then tested once on 2013 to 2026.

1. **Is it real?** Do four different curve models agree on the direction of the gap?
2. **Is it worth trading?** Is the expected gain bigger than the cost?
3. **Is it still working?** Has the gap been moving, or stuck on one side for six months?

## Results (bp per trade before costs, number of trades in brackets)

| Checks passed | 1992 to 2012 | 2013 to 2026 | 2013 to 2026, after a 2bp cost |
| --- | --- | --- | --- |
| 0 | -0.13 (18) | +0.20 (270) | -1.80 |
| 1 | +1.10 (266) | +0.31 (463) | -1.69 |
| 2 | +1.55 (127) | +1.21 (108) | -0.79 |
| 3 | +4.71 (28) | +5.67 (2) | +3.67 |
| 2 or 3 | +2.12 (155) | +1.29 (110) | -0.71 |
| all signals | +1.41 (439) | +0.41 (843) | -1.59 |

- **Statistically real, but not worth trading on its own.** Since 2013 the signal has a t-statistic of 5.7 and an average profit of 0.4bp, against a 2bp cost.
- **The checks help.** Trades passing two or three earned 1.29bp, against 0.27bp for the rest (t = 3.4). That pays only if the bid-ask spread is below about 0.65bp.
- **Gaps close more slowly than they used to.** Half of a gap closed in about three months before 2013. Since then, 65% is still open after six.

## Run it

```
pip install -r requirements.txt
python pipeline.py                     # steps 1 to 9, about 4 minutes; each step checks itself
python -m pytest tests/checks.py -v    # 16 tests
python build_site.py                   # rebuilds the paper and docs/index.html (needs LaTeX with the acmart class, and pandoc)
```

Download the three data files first: see `data_raw/README.md`.

| Step | File | What it does |
| --- | --- | --- |
| 1 | `1_cleaning.py` | Joins the three Reserve Bank files, drops indexed bonds and one-day errors |
| 2 | `2_pricing.py` | Turns yields into prices, coupons included |
| 3 | `3_curves.py` | Fits four models a day: Nelson-Siegel, Svensson, spline, nearest neighbours |
| 4 | `4_trades.py` | Hedges each bond with its neighbours, costs nothing to hold, starts the next day |
| 5 | `5_real.py` | Do the models agree, and does it matter? |
| 6 | `6_costs.py` | What is left after costs |
| 7 | `7_fading.py` | How fast gaps close, and which get stuck |
| 8 | `8_trust.py` | The main test, forecasts and robustness |
| 9 | `9_cases.py` | The examples on the page, and every bond on the latest day |

The paper is in `report/template.tex` (ACM conference format), its references in `report/references.bib` and its figures in `paper_figures.py`.
`rules.json` holds the choices fixed before the test. `trust.py` applies them, and `bond_tools.py` holds the bond maths.

## Limits

- In May 2013 the data changed from a dealer survey to the Reserve Bank's own assessments, close to where the test starts. This could explain part of the smaller profit.
- Costs are assumed, because the data has no bid and ask prices. Borrowing a bond to sell it isn't included.
- Only 110 test trades passed two or more checks, and only 2 passed all three.

*Independent student project. Source: Reserve Bank of Australia 2026. Not affiliated with any company. Not investment advice.*
