"""Paths and study-design constants shared by every script.

The study design (fixed by the hosting lab):
- Cohort B only.
- For each participant we keep the first run of N_DAYS consecutive *complete*
  calendar days (>= MIN_BIN_COVERAGE of the 96 expected 15-min bins).
- Days REF_DAYS (8..12) form the fixed reference period whose mean glucose and
  CV are the targets.
- Input windows of k days end `gap` days before the reference period:
  input days = [8 - gap - k, 7 - gap]; this requires gap <= 7 - k.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(os.environ.get("CGM_RAW_DIR", ROOT))
GLUCOSE_CSV = RAW_DIR / "glucose.csv"
METADATA_CSV = RAW_DIR / "metadata.csv"

PROCESSED_DIR = ROOT / "data" / "processed"
CGM_PARQUET = PROCESSED_DIR / "cgm_cohortB_12d.parquet"
PARTICIPANTS_PARQUET = PROCESSED_DIR / "participants.parquet"
SPLITS_PARQUET = PROCESSED_DIR / "splits.parquet"

RESULTS_DIR = ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = ROOT / "figures"

COHORT = "cohort_b"
# Raw timestamps are UTC (verified on daylight-saving nights: no missing or repeated
# local hour); days and hours of the day are defined in Swiss local time.
TIMEZONE = "Europe/Zurich"
GLUCOSE_RANGE = (2.2, 27.8)   # FreeStyle Libre reporting range, mmol/L
FLAT_RUN_MIN = 12             # >= 12 identical consecutive readings (~3 h) = sensor artefact
BIN = "15min"
BIN_SHIFT_MIN = 10            # a reading >= 10 min after the previous one in its bin moves to the next bin
BINS_PER_DAY = 96
MIN_BIN_COVERAGE = 0.75
N_DAYS = 12
REF_DAYS = list(range(8, 13))
INPUT_LENGTHS = [1, 2, 3, 5, 7]
RANDOM_SEED = 0

# Outer evaluation: repeated K-fold over participants (frozen in SPLITS_PARQUET).
N_FOLDS = 5
N_REPEATS = 5


def input_days(k: int, gap: int = 0) -> list[int]:
    """Study days used as input for a window of k days ending `gap` days before day 8."""
    if k < 1 or gap < 0 or gap > REF_DAYS[0] - 1 - k:
        raise ValueError(f"invalid window k={k}, gap={gap}; need 1 <= k and 0 <= gap <= {REF_DAYS[0] - 1} - k")
    last = REF_DAYS[0] - 1 - gap
    return list(range(last - k + 1, last + 1))


def all_windows() -> list[tuple[int, int]]:
    """Every (k, gap) pair allowed by the 12-day design."""
    return [(k, g) for k in INPUT_LENGTHS for g in range(0, REF_DAYS[0] - k)]
