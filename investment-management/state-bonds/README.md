# Can you trust a cheap state bond?

**Three checks for bond trades were written using Commonwealth bonds. Do they still work, unchanged, on bonds issued by the states?**

[Interactive page](https://oliviazhen.github.io/outreach/investment-management/state-bonds/docs/) · [Read the paper](docs/report.pdf)

Daily yields on 215 bonds from Australia's eight states and territories, May 2013 to December 2026. Each gap of 2bp or more between a bond and its own state's curve becomes a hedged trade held for three months. No rule was changed or fitted here: `rules.json` is copied from [the Commonwealth study](../bond-mispricing).

## Results

| Check | Passed | Failed | Difference in the same month |
| --- | --- | --- | --- |
| Four models agree | +1.04bp (2,171 trades) | +0.37bp (703) | +0.91bp (t = 5.0) |
| Expected gain beats the cost | +2.38bp (61) | +0.84bp (2,813) | +2.09bp (t = 3.1) |
| Gap has been moving, not stuck | +0.87bp (728) | +0.88bp (2,146) | -0.27bp (t = -1.3) |

- **The signal is there, but costs more than it earns.** +0.88bp a trade on average, against an assumed 2bp cost.
- **Agreement between models travels.** It helped more here than in the market it came from, and in all eight states and territories.
- **The rule about stuck gaps doesn't.** State bond gaps can sit still for months and still close, so the rule throws away three trades in four for nothing.

## Run it

```
pip install -r requirements.txt
python pipeline.py                     # each step checks itself
python -m pytest tests/checks.py -v    # recalculates key results separately
python build_site.py                   # rebuilds the paper and docs/index.html (needs LaTeX with the acmart class, and pandoc)
```

Download the data first: see `data_raw/README.md`.

| Step | File | What it does |
| --- | --- | --- |
| 1 | `1_cleaning.py` | Reads the Reserve Bank's file, one sheet per state |
| 2 | `2_pricing.py` | Turns yields into prices, coupons included |
| 3 | `3_curves.py` | Fits four models a day for each state |
| 4 | `4_trades.py` | Hedges each bond with its own state's neighbours, starting the next day |
| 5 | `5_results.py` | Tests the three checks |
| 6 | `6_cases.py` | The examples on the page, and every bond on the latest day |

`rules.json` holds every choice made. The paper is in `report/template.tex`, and `build_site.py` fills in its numbers from `outputs/`.

## Limits

- Yields are the Reserve Bank's assessments, not traded prices. Bonds that rarely trade may be smoothed.
- Costs are assumed, and state bonds are likely to cost more to trade than 2bp.
- The years overlap with the Commonwealth test, so the two results aren't fully separate.

*Independent student project. Source: Reserve Bank of Australia 2026, tables F16 and F16.1. Not affiliated with any company. Not investment advice.*
