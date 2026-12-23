"""Settings for the Otahuhu-Benmore gap pipeline. Change values here, not in the code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"          # monthly CSVs as downloaded
CLEAN_DIR = ROOT / "data" / "clean"      # filtered two-node data
OUT_DIR = ROOT / "outputs"               # charts, tables, summary

# Electricity Authority monthly final price files (they redirect to Azure blob storage).
BASE_URL = (
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/"
    "DispatchAndPricing/FinalEnergyPrices/ByMonth/{yyyymm}_FinalEnergyPrices.csv"
)
FIRST_MONTH = "2009-09"                  # earliest monthly file
RTP_START = "2022-11-01"                 # real-time pricing began; prices before/after differ

# The two ASX futures reference nodes.
NORTH = "OTA2201"                        # Otahuhu
SOUTH = "BEN2201"                        # Benmore

# Gap thresholds in $/MWh (gap = Otahuhu minus Benmore).
GAP_THRESHOLDS = [20, 50, 100]
EVENT_THRESHOLD = 100                    # half-hours with |gap| above this form "gap events"

# Stress definition (daily average price at either node).
STRESS_DAILY_AVG = 300                   # $/MWh
STRESS_MERGE_DAYS = 3                    # stressed days this close together form one episode

# Triggers.
PRICE_TRIGGERS = [500, 750]              # a market maker's proposed levels, applied to the forward proxy
FORWARD_PROXY_DAYS = 30                  # rolling average of daily price, a stand-in for futures settlements
VOL_WINDOW_DAYS = 20                     # window for realised volatility
VOL_QUANTILE = 0.95                      # volatility threshold = this quantile of the calibration period
CALIBRATION_END = "2017-12-31"           # thresholds set on data up to here, tested after
FALSE_ALARM_HORIZON_DAYS = 10            # a trigger day is a false alarm if no stress follows within this
LEAD_WINDOW_DAYS = 30                    # look this far before an episode for an early warning

# Illustrative hedge position.
POSITION_MW = 12

# Fallbacks for a month that isn't finalised in ByMonth yet:
INCOMPLETE_URL = (
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/"
    "DispatchAndPricing/FinalEnergyPrices/ByMonth/{yyyymm}_FinalEnergyPrices_incomplete.csv"
)
DAILY_URL = (
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/"
    "DispatchAndPricing/FinalEnergyPrices/{yyyymmdd}_FinalEnergyPrices.csv"
)
