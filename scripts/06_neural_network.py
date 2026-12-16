"""Do small neural networks (MLP) beat ridge? Optional extension, gap-0 windows only.

Uses the same outer splits and inner folds as 04_train_models.py and writes
aggregated results to results/models/mlp_*.csv.

Usage
    PYTHONPATH=. python scripts/06_neural_network.py            # all k, 5 x 5 outer folds
    PYTHONPATH=. python scripts/06_neural_network.py --quick    # outer repeat 0 only
"""

import argparse
import time

import pandas as pd

from src.cgm_days import config as C
from src.cgm_days import models as M
from src.cgm_days import neural as N

MODELS_DIR = C.RESULTS_DIR / "models"


def parse_args() -> argparse.Namespace:
    """Read the command-line options (see --help)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="outer repeat 0 only (5 splits instead of 25)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel workers (one task per window x split)")
    return parser.parse_args()


def main():
    """Compare the MLPs with ridge and the direct baselines, save the results and print the main numbers.

    Writes in results/models/: mlp_metrics_per_fold.csv, mlp_summary_regression.csv,
    mlp_vs_ridge.csv (paired per-fold difference) and mlp_hparams.csv.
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