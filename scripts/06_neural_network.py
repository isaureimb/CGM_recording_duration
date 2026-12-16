"""Check whether a small neural network (MLP) beats ridge on the gap-0 windows.

Runs the direct estimate, the calibrated direct estimate, ridge (cgm) and two MLPs
('mlp' and 'mlp_residual', see cgm_days.neural) on the same frozen outer splits and
the same inner folds as the main benchmark (04_train_models.py), then compares every
model with ridge fold by fold.

Writes (aggregated results only, no participant-level data)
- results/models/mlp_metrics_per_fold.csv
- results/models/mlp_summary_regression.csv (mean and SD over outer test folds)
- results/models/mlp_vs_ridge.csv (paired per-fold difference with ridge)
- results/models/mlp_hparams.csv (selected network size and weight decay per split)

Usage
    uv run python scripts/06_neural_network.py            # gap 0, all k, 5 x 5 outer folds
    uv run python scripts/06_neural_network.py --quick    # gap 0, all k, outer repeat 0 only
"""

import argparse
import time

import pandas as pd

from src.cgm_days import config as C
from src.cgm_days import models as M
from src.cgm_days import neural as N

MODELS_DIR = C.RESULTS_DIR / "models"


def parse_args() -> argparse.Namespace:
    """
    Define and read the command-line options of the script.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="outer repeat 0 only (5 splits instead of 25)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel workers (one task per window x split)")
    return parser.parse_args()


def main():
    """
    Compare small neural networks with ridge and the direct baselines at gap 0, on the same outer splits
    and inner folds as the main benchmark. Save the aggregated results and print the MAE and the paired
    differences with ridge.
    """
    args = parse_args()
    windows = [(k, 0) for k in C.INPUT_LENGTHS]
    repeats = [0] if args.quick else None

    start = time.perf_counter()
    out = M.run_benchmark(windows, repeats, n_jobs=args.n_jobs, specs_fn=N.mlp_specs,
                          with_classification=False, with_importance=False)
    print(f"neural network benchmark: {len(windows)} windows, {(time.perf_counter() - start) / 60:.1f} min")

    per_fold = M.fold_metrics(out["regression"], "regression")
    summary = M.summarise(per_fold)
    comparison = N.compare_to_reference(per_fold)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(MODELS_DIR / "mlp_metrics_per_fold.csv", index=False)
    summary.to_csv(MODELS_DIR / "mlp_summary_regression.csv", index=False)
    comparison.to_csv(MODELS_DIR / "mlp_vs_ridge.csv", index=False)
    out["hparams"].to_csv(MODELS_DIR / "mlp_hparams.csv", index=False)

    pd.set_option("display.width", 160)
    print("\nMAE (mean over outer test folds; mmol/L for ref_mean, CV points for ref_cv)")
    print(summary.pivot_table(index=["target", "model"], columns="k", values="mae_mean").round(3))
    print("\nPaired with ridge (diff < 0 = better than ridge)")
    print(comparison[comparison["model"].str.startswith("mlp")]
          [["target", "model", "k", "mae", "mae_reference", "diff_mean", "diff_sd", "frac_folds_better"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()