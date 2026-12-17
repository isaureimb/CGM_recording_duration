"""Build all derived datasets in data/processed/: 12-day CGM windows, covariates, targets, splits, features.

Usage: PYTHONPATH=. python scripts/01_prepare_data.py
(raw CSV files: see config.RAW_DIR; missing files are downloaded from Hugging Face)
"""

from src.cgm_days import config as C
from src.cgm_days.data import build_cgm_window, build_participants, make_splits
from src.cgm_days.features import build_features, build_targets, feature_path


def main():
    """Run the data preparation and save every derived table to data/processed/.

    Writes the 12-day CGM table, the participant covariates, the targets (days 8-12),
    the frozen outer splits and one feature table per input window (k, gap) in
    data/processed/features/. All other scripts read these files, so this one runs first.
    """
    (C.PROCESSED_DIR / "features").mkdir(parents=True, exist_ok=True)

    cgm = build_cgm_window()
    cgm.to_parquet(C.CGM_PARQUET)
    print(f"cgm window: {cgm['user_id'].nunique()} participants, {len(cgm)} 15-min bins")

    participants = build_participants(cgm)
    participants.to_parquet(C.PARTICIPANTS_PARQUET)

    targets = build_targets(cgm)
    targets.to_parquet(C.PROCESSED_DIR / "targets.parquet")
    print(targets.describe().round(2).to_string())

    make_splits(targets["user_id"].to_numpy()).to_parquet(C.SPLITS_PARQUET)

    for k, gap in C.all_windows():
        build_features(cgm, k, gap).to_parquet(feature_path(k, gap))
        print(f"features k={k} gap={gap}")


if __name__ == "__main__":
    main()