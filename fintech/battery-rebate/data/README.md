# Data

Three files from the Clean Energy Regulator's [small-scale installation postcode data](https://cer.gov.au/markets/reports-and-data/small-scale-installation-postcode-data) page, release of 30 November 2026 (installs to 31 October 2026). Each has one row per postcode and one column per month from July 2025, when batteries became eligible for certificates.

| File in `raw/` | CER title |
|---|---|
| `sgu-battery-installations-2011-to-present-and-totals.csv` | SGU-Battery – Installations – 2011 to present and totals |
| `sgu-battery-capacity-2011-to-present-and-totals.csv` | SGU-Battery – Capacity – 2011 to present and totals (usable kWh) |
| `sres-postcode-data-small-scale-technology-certificates-2025-to-present-and-totals.csv` | SRES postcode data – Small-scale technology certificates – 2025 to present and totals |

To update: download the latest versions of these three CSVs, replace the files here (same names), update `EXPECTED_TOTAL` in `run_all.py` to the new file total, and rerun `python run_all.py`. Recent months will have been revised upward as late certificates are filed.

Check the Clean Energy Regulator's copyright and attribution terms before redistributing these files.
