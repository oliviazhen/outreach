# The last rebate cut tells us what April will look like

**An outside-in forecast of how the April 2027 cut to Australia's home battery rebate will move battery installs, and what that means for a green lender's renewable originations.**

Interactive page: `docs/index.html` (published with GitHub Pages, see below).

![Battery capacity installed a month, recorded and forecast](outputs/charts/capacity_forecast.png)

## The question

Renewable-energy lending is Plenti's fastest-growing business: originations rose 92% to $204m in 1H27, and 96% of the solar installs it financed included a battery. On 11 December 2026 the government cut $3.2bn from the Cheaper Home Batteries Program, with lower rebates from 1 April 2027 and quarterly step-downs until the program closes at the end of 2029.

How big will the rush before April be, how deep the dip after, and what does it do to renewable lending by quarter?

## The approach: use the last cut as a natural experiment

Australia has already been through this. The rebate was cut on 1 May 2026, and the Clean Energy Regulator publishes monthly battery installs, usable capacity and certificates for every postcode. So rather than assume how buyers will react, the model **measures how they reacted last time** and scales that response to the size of the 2027 cut.

1. **Rebuild the rebate formula** from the published rules, checked against the government's worked examples (10 kWh: $2,516 in December 2026, $1,850 from April 2027).
2. **Measure the 2026 response** by state: the rush before 1 May, the dip after it, and the new normal.
3. **Split demand into count and size.** Installs × average battery size = total capacity installed. Capacity matters because loan size follows battery size.
4. **Scale to 2027** by dollars at stake for today's average battery: the February–April 2027 cuts take about $1,221 off a typical 26 kWh battery, against $2,664 in May 2026.
5. **Convert to Plenti's quarters** using its own ratio of renewable lending to batteries installed nationally.

## What the data shows

| | Australia |
|---|---|
| Extra installs in March and April 2026, above normal | **+65,619** (1.7 months of normal demand) |
| April 2026 installs / capacity vs normal | 2.3× installs, **3.0× capacity** (batteries got bigger: 31 → 37 kWh) |
| New normal (Jul–Aug 2026) vs before | installs −20%, **capacity −26%** (fewer and smaller batteries) |
| Average battery now | 25.5 kWh |
| WA rush | 0.7 months of normal, about a third of NSW, VIC or QLD (WA has its own state scheme) |

## The forecast

![Renewable originations by quarter](outputs/charts/quarters.png)

| Plenti quarter | Installs | × Avg size | = Capacity | Originations | vs no change | Counting batteries only |
|---|---|---|---|---|---|---|
| Q3 FY27 (Oct–Dec 2026) | 98,987 | 26.7 kWh | 2,641 MWh | **$90m** | +12% | $86m |
| Q4 FY27 (Jan–Mar 2027) | 109,754 | 29.1 kWh | 3,197 MWh | **$109m** | +35% | $95m |
| Q1 FY28 (Apr–Jun 2027) | 76,268 | 23.1 kWh | 1,765 MWh | **$60m** | −25% | $66m |

"No change" holds demand at its July–August 2026 level (about $80m a quarter). The range on each quarter applies the weakest and strongest state response among NSW, VIC, QLD and SA (0.71× to 1.16× the national rush). Counting batteries alone understates the swing, because people buy bigger batteries before a cut and smaller ones after.

## Method in detail

Months are indexed from July 2025. Data runs to 31 October 2026.

- **Normal before the cut:** mean of October 2025, November 2025 and February 2026. December and January are excluded (the 1 January 2026 step-down and holidays), as are March and April (the rush).
- **New normal:** mean of July and August 2026. September is partly filed and October only about half filed: installers have 12 months to create certificates.
- **Rush:** installs above normal in March + April 2026, in months of normal demand. **Dip:** shortfall below the new normal in May and June 2026.
- **Scaling factors** (dollars at stake for today's average battery, 2027 against 2026):
  - December rush: 1 Jan 2027 step-down ÷ 1 Jan 2026 step-down (0.82)
  - February–March rush and April–May dip: 1 Mar + 1 Apr 2027 cuts ÷ 1 May 2026 cut (0.46)
  - New level: December 2026 → April 2027 cut ÷ 1 May 2026 cut (0.78)
- **Forecast months:** Dec 2026 = rush scaled from Dec 2025; Jan 2027 = Jan 2026 ratio (holidays included, unscaled); Feb/Mar 2027 = scaled rush, split as in Mar/Apr 2026; Apr/May 2027 = scaled dip on the new level.
- The same steps run on installs and on capacity (MWh).
- **Dollars:** $204m of 1H27 renewable originations ÷ 234,168 batteries installed April–September 2026 = about $870 per battery. On capacity this is $870 ÷ 25.5 kWh, about $34 per kWh, so the two methods agree at today's battery size and differ only as size changes.

## Limitations

- **No seasonality.** The program has run less than 18 months, so the December–January pattern comes from one year.
- **Late filing.** Recent months are revised upward as certificates are created. Only one release of the data is used, so there is no correction yet; the baseline is if anything understated.
- **Linear scaling by dollars** is an assumption. Installer capacity may have capped the April 2026 rush, which would make the true response larger. The page's "Buyer reaction vs 2026" slider shows the sensitivity.
- **The −20% new normal** mixes the price effect with buyers pulled forward and the program leaving its launch phase.
- **The lending ratio** includes solar-only loans and assumes Plenti's share holds.
- **The March 2027 tier change** may move large-battery buyers into February. The model copies 2026's timing.
- Rebate rules are as announced on 11 December 2026 and are subject to regulations being made.

## Run it

```bash
pip install -r requirements.txt
python run_all.py        # tables in outputs/, charts in outputs/charts/, page in docs/index.html
python -m pytest -q      # 19 tests
```

`run_all.py` checks that the loaded data sums to the file's own total (582,649 batteries) and that the rebate formula reproduces the published examples before it builds anything.

### Repository layout

```
data/raw/                 Clean Energy Regulator battery files (see data/README.md)
src/batteryfx/load.py     read and reshape the postcode files; postcode -> state
src/batteryfx/rebate.py   rebate rules and certificate formula
src/batteryfx/model.py    measure the 2026 response, scale to 2027, forecast, quarters
run_all.py                full pipeline
site/template.html        interactive page (data slot filled by run_all.py)
docs/index.html           built page for GitHub Pages
outputs/                  monthly_by_state.csv, measures_by_state.csv, forecast_monthly.csv, quarters.csv, charts
tests/test_model.py       data, formula and forecast checks
```

The interactive page recomputes the same model in the browser so the sliders work live; `tests/test_model.py` checks the Python model gives the page's default numbers.

### Publish the page

In the repository settings, open **Pages**, set the source to the `main` branch and the `/docs` folder, and save. The page will appear at `https://<your-username>.github.io/<repo-name>/`.

## Sources

- Clean Energy Regulator, [small-scale installation postcode data](https://cer.gov.au/markets/reports-and-data/small-scale-installation-postcode-data) (battery installations, usable capacity and certificates, released 30 November 2026)
- Clean Energy Regulator, [changes announced to the Cheaper Home Batteries Program](https://cer.gov.au/news-and-media/news/2026/december/changes-announced-to-cheaper-home-batteries-program) (11 December 2026)
- SolarCalculator, [Cheaper Home Batteries program cut](https://solarcalculator.com.au/blog/cheaper-home-batteries-program-cut/) (rebate schedule and worked examples)
- Plenti Group, 1H27 results (24 November 2026)

*Independent analysis from public data. Not affiliated with or endorsed by Plenti, and not financial advice.*
