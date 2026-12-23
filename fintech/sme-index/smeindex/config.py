"""Settings for the Shift SME Index signal pipeline.

Everything marked ASSUMED is a guess that Shift has not published. Each one
is a single number here so it can be replaced with Shift's real figure.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"

# Raw files extracted from shift.com.au chart data (page source), 17 Dec 2026.
RAW_FILES = {
    "size": RAW / "fig2_size_nov2026.csv",          # report page, Nov 2026 vintage
    "states": RAW / "fig3_4_states_nov2026.csv",     # report page, Nov 2026 vintage
    "industries": RAW / "fig5_6_industries_nov2026.csv",
    "abs": RAW / "methodology_abs_sep2026.csv",      # methodology page, Sep 2026 vintage
}

SEGMENTS = {
    "size": ["small", "established", "corporate"],
    "state": ["nsw", "vic", "qld", "wa", "sa"],
    "industry": ["construction", "retail", "accommodation_food",
                 "rental_real_estate", "transport", "manufacturing", "professional"],
}

# Values printed on Shift's pages, used to check the extraction.
KNOWN_VALUES = {
    ("national", "2026-11-30"): 49.26,   # report: 49.3
    ("wa", "2026-11-30"): 46.89,         # report: 46.9
    ("sa", "2026-11-30"): 51.66,         # report: 51.7
    ("transport", "2026-11-30"): 52.0,   # report: 52.0
}

# --- Index construction (from Shift's methodology page) ---
ROLL = 3            # rolling 3-month average
FLAT_BAND = 2.0     # +/-2% counts as flat (documented, not used directly)

# --- Sampling assumptions (all information is assumed from Shift but can be easily replaced) ---
N_NATIONAL = 6000          # "more than 6,000 Shift customers" (published lower bound)
P_FLAT = 0.20              # ASSUMED share of businesses within +/-2% in a month
DEFF = 1.5                 # ASSUMED design effect from ABS reweighting
RHO = 0.0                  # ASSUMED corr. of sample means in adjacent months
# ASSUMED cell sizes: shares of the national sample. Replace with Shift's counts.
CELL_SHARE = {
    "small": 0.55, "established": 0.35, "corporate": 0.10,
    "nsw": 0.33, "vic": 0.26, "qld": 0.20, "wa": 0.10, "sa": 0.07,
    "construction": 0.15, "retail": 0.10, "accommodation_food": 0.07,
    "rental_real_estate": 0.06, "transport": 0.07, "manufacturing": 0.08,
    "professional": 0.12,
}

# --- Analysis windows ---
POST_COVID_START = "2023-01-31"     # robustness: drop 2021-22 reopening swings
OOS_START = "2023-01-31"            # first month forecast out of sample
ABS_MAX_LAG = 6
