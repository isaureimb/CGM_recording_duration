"""Benchmark of all models on every input window with nested cross-validation.

Writes the out-of-fold predictions to results/predictions/, the tables to
results/models/ and the diagnostic figures to figures/models_*.png.

Usage: PYTHONPATH=. python scripts/04_train_models.py   (22 windows x 25 outer splits)
"""

import time

import pandas as pd

from src.cgm_days import config as C
from src.cgm_days import models as M
from src.cgm_days import model_diagnostics as D

MODELS_DIR = C.RESULTS_DIR / "models"


def run_benchmark() -> None:
    """Fit all models and save the outputs of the benchmark.

    Writes results/predictions/{regression,classification}.parquet and, in
    results/models/, hparams.csv, permutation_importance.csv and ridge_coefficients.csv.
    """
    windows = C.all_windows()
    start = time.perf_counter()
    out = M.run_benchmark(windows, n_jobs=-1)
    runtime = time.perf_counter() - start
    print(f"benchmark: {len(windows)} windows, {runtime / 60:.1f} min")

    C.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for task in ("regression", "classification"):
        out[task].to_parquet(C.PREDICTIONS_DIR / f"{task}.parquet", index=False)
    out["hparams"].to_csv(MODELS_DIR / "hparams.csv", index=False)
    out["importance"].to_csv(MODELS_DIR / "permutation_importance.csv", index=False)
    out["coefficients"].to_csv(MODELS_DIR / "ridge_coefficients.csv", index=False)


def write_summaries() -> None:
    """Summary tables from the saved predictions (no model is refitted).

    Writes in results/models/: summary_*.csv (mean and SD of the metrics over the
    outer test folds) and the feature summaries *_summary.csv.
    """
    for task in ("regression", "classification"):
        per_fold = M.fold_metrics(pd.read_parquet(C.PREDICTIONS_DIR / f"{task}.parquet"), task)
        M.summarise(per_fold).to_csv(MODELS_DIR / f"summary_{task}.csv", index=False)
    for name, value in (("permutation_importance", "importance"), ("ridge_coefficients", "coefficient")):
        per_split = pd.read_csv(MODELS_DIR / f"{name}.csv")
        M.summarise_by_feature(per_split, value).to_csv(MODELS_DIR / f"{name}_summary.csv", index=False)


def main():
    """Run the benchmark, then the summary tables and the diagnostic figures."""
    run_benchmark()
    write_summaries()
    D.make_diagnostic_figures(n_jobs=-1)


if __name__ == "__main__":
    main()