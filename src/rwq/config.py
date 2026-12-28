"""Shared constants. Every number that shapes the results lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "samples.parquet"
RESULTS_DIR = ROOT / "results"

GRQA_RECORD = "15335450"  # Zenodo record of GRQA v1.4 (CC BY 4.0)
GRQA_URL = f"https://zenodo.org/records/{GRQA_RECORD}/files/GRQA_data_v1.4.zip?download=1"
PARAMETERS = ["NO3N", "TEMP", "pH", "DO", "DOSAT"]

# EU Nitrates Directive: 25 mg/L nitrate (NO3) is the "watch" level, 50 mg/L is the
# drinking-water limit. GRQA reports nitrate as nitrogen (NO3-N), so convert with the
# molar masses of N (14.007) and NO3 (62.004).
NO3_TO_N = 14.007 / 62.004
THRESHOLD_NO3N = 25 * NO3_TO_N          # 5.65 mg/L NO3-N
DRINKING_LIMIT_NO3N = 50 * NO3_TO_N     # 11.29 mg/L NO3-N

START_DATE = "1990-01-01"
RANDOM_STATE = 42
N_FOLDS = 5
STATION_GRID_DEG = 0.01   # samples within ~1 km are treated as one station
REGION_GRID_DEG = 2.0     # 2 x 2 degree blocks (~200 km) for the "new region" test
TIME_SPLIT_YEAR = 2013    # "future years" test: train before, test from this year on
TARGET_RECALL = 0.90      # screening: catch at least 90% of high-nitrate samples

# Physically plausible ranges; values outside are treated as data errors and dropped.
VALID_RANGES = {"temp": (-1, 40), "ph": (3, 11), "oxygen": (0, 25), "oxygen_sat": (0, 300), "no3n": (0, 200)}
