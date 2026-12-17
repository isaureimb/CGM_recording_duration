"""Paths and study-design constants shared by all modules.

Raw data are read from data/; missing raw files are downloaded there from the
Hugging Face dataset HF_DATASET (see ensure_raw_data).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_FILES = ("glucose.csv", "metadata.csv")
HF_DATASET = os.environ.get("CGM_HF_DATASET", "lilarein/MLproject2")

RAW_DIR = ROOT / "data"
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
GLUCOSE_RANGE = (2.2, 27.8)   
FLAT_RUN_MIN = 12             # >= 12 identical consecutive readings (~3 h) 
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


def ensure_raw_data() -> None:
    """Download the raw files that are missing from RAW_DIR from the Hugging Face dataset.

    Files already present are left untouched, so a manual download always takes
    precedence. A private or gated dataset needs a token in $HF_TOKEN (or a prior
    `huggingface-cli login`).

    Raises:
        ImportError: if a file is missing and huggingface_hub is not installed.
    """
    missing = [name for name in RAW_FILES if not (RAW_DIR / name).exists()]
    if not missing:
        return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as err:
        raise ImportError(f"{', '.join(missing)} not found in {RAW_DIR}; install huggingface_hub to download "
                          f"them from {HF_DATASET}, or place them there yourself") from err
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in missing:
        print(f"downloading {name} from huggingface.co/datasets/{HF_DATASET} to {RAW_DIR}")
        hf_hub_download(repo_id=HF_DATASET, filename=name, repo_type="dataset", local_dir=RAW_DIR)


def input_days(k: int, gap: int = 0) -> list[int]:
    """Study days used as input for a window of k days that ends `gap` days before day 8.

    Examples: k=3, gap=0 -> [5, 6, 7]; k=3, gap=2 -> [3, 4, 5]. The window must fit
    inside days 1-7, so that input and reference days never overlap.

    Parameters:
        k (int): number of input days.
        gap (int): number of days left out between the last input day and day 8.

    Returns:
        list[int]: the input study days, in increasing order.

    Raises:
        ValueError: if the window does not fit inside days 1-7.
    """
    if k < 1 or gap < 0 or gap > REF_DAYS[0] - 1 - k:
        raise ValueError(f"invalid window k={k}, gap={gap}; need 1 <= k and 0 <= gap <= {REF_DAYS[0] - 1} - k")
    last = REF_DAYS[0] - 1 - gap
    return list(range(last - k + 1, last + 1))


def all_windows() -> list[tuple[int, int]]:
    """Every (k, gap) input window allowed by the 12-day design.

    k takes the values of INPUT_LENGTHS and gap goes from 0 to 7 - k, which gives
    22 windows. The windows with gap = 0 form the main duration comparison; the
    others are the optional gap extension of the project guide.

    Returns:
        list[tuple[int, int]]: the (k, gap) pairs.
    """
    return [(k, g) for k in INPUT_LENGTHS for g in range(0, REF_DAYS[0] - k)]