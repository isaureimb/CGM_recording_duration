"""Build every derived dataset: 12-day CGM windows, covariates, targets, frozen splits, features.

Usage: uv run python scripts/01_prepare_data.py
"""

from src.cgm_days import config as C
from src.cgm_days.data import build_cgm_window, build_participants, make_splits
from src.cgm_days.features import build_features, build_targets, feature_path


def main():
    """
    Run the full data preparation pipeline and save each derived dataset to parquet: the CGM windows,
    the participant covariates, the targets, the data splits, and one feature table per input window (k
    input days, gap before the reference period). The other scripts rely on these files, so this one has
    to be run first.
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