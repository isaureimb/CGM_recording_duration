"""Benchmark of all models on every input window with nested cross-validation.

Writes the out-of-fold predictions to results/predictions/, the tables to
results/models/ and the diagnostic figures to figures/models_*.{pdf,png}.

Usage
    PYTHONPATH=. python scripts/04_train_models.py                           # 22 windows x 25 outer splits
    PYTHONPATH=. python scripts/04_train_models.py --quick                   # gap 0, outer repeat 0 only
    PYTHONPATH=. python scripts/04_train_models.py --start-year-sensitivity  # sensitivity analysis only
"""

import argparse
import json
import time

import pandas as pd

from src.cgm_days import config as C
from src.cgm_days import models as M
from src.cgm_days import model_diagnostics as D

MODELS_DIR = C.RESULTS_DIR / "models"


def parse_args() -> argparse.Namespace:
    """Read the command-line options (see --help)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="only gap=0 windows and outer repeat 0")
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel workers (one task per window x split)")
    parser.add_argument("--skip-benchmark", action="store_true",
                        help="reuse saved predictions: only recompute summaries (and diagnostics)")
    parser.add_argument("--skip-diagnostics", action="store_true", help="do not compute the diagnostic figures")
    parser.add_argument("--start-year-sensitivity", action="store_true",
                        help="only run the start-year sensitivity analysis (separate output files)")
    return parser.parse_args()


def run_benchmark(quick: bool, n_jobs: int) -> None:
    """Fit all models and save the outputs of the benchmark.

    Writes results/predictions/{regression,classification}.parquet and, in
    results/models/, hparams.csv, permutation_importance.csv, ridge_coefficients.csv
    and run_info.json. With quick=True, only gap-0 windows and outer repeat 0 are run.
    """
    windows = [(k, 0) for k in C.INPUT_LENGTHS] if quick else C.all_windows()
    repeats = [0] if quick else None
    start = time.perf_counter()
    out = M.run_benchmark(windows, repeats, n_jobs=n_jobs)
    runtime = time.perf_counter() - start
    print(f"benchmark: {len(windows)} windows, {runtime / 60:.1f} min")

    C.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for task in ("regression", "classification"):
        out[task].to_parquet(C.PREDICTIONS_DIR / f"{task}.parquet", index=False)
    out["hparams"].to_csv(MODELS_DIR / "hparams.csv", index=False)
    out["importance"].to_csv(MODELS_DIR / "permutation_importance.csv", index=False)
    out["coefficients"].to_csv(MODELS_DIR / "ridge_coefficients.csv", index=False)
    run_info = {"quick": quick, "n_windows": len(windows), "repeats": repeats or list(range(C.N_REPEATS)),
                "runtime_minutes": round(runtime / 60, 2), "n_jobs": n_jobs}
    (MODELS_DIR / "run_info.json").write_text(json.dumps(run_info, indent=2))


def write_summaries() -> None:
    """Summary tables from the saved predictions (no model is refitted).

    Writes in results/models/: metrics_per_fold_*.csv, summary_*.csv (mean and SD over
    outer test folds) and the feature summaries *_summary.csv.
    """
    for task in ("regression", "classification"):
        per_fold = M.fold_metrics(pd.read_parquet(C.PREDICTIONS_DIR / f"{task}.parquet"), task)
        per_fold.to_csv(MODELS_DIR / f"metrics_per_fold_{task}.csv", index=False)
        M.summarise(per_fold).to_csv(MODELS_DIR / f"summary_{task}.csv", index=False)
    for name, value in (("permutation_importance", "importance"), ("ridge_coefficients", "coefficient")):
        per_split = pd.read_csv(MODELS_DIR / f"{name}.csv")
        M.summarise_by_feature(per_split, value).to_csv(MODELS_DIR / f"{name}_summary.csv", index=False)


def run_start_year_sensitivity(n_jobs: int) -> None:
    """Does adding start-year indicators change the results of ridge and calibrated direct (gap 0)?

    Writes results/models/sensitivity_start_year{,_per_fold}.csv; the main benchmark
    outputs are not touched.
    """
    windows = [(k, 0) for k in C.INPUT_LENGTHS]
    start = time.perf_counter()
    out = M.run_benchmark(windows, n_jobs=n_jobs, specs_fn=M.start_year_specs, with_classification=False,
                          with_importance=False)
    print(f"start-year sensitivity: {(time.perf_counter() - start) / 60:.1f} min")
    per_fold = M.fold_metrics(out["regression"], "regression")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(MODELS_DIR / "sensitivity_start_year_per_fold.csv", index=False)
    M.paired_comparison(per_fold).to_csv(MODELS_DIR / "sensitivity_start_year.csv", index=False)


def main():
    """Run the start-year sensitivity analysis alone, or the benchmark, summaries and diagnostics."""
    args = parse_args()
    if args.start_year_sensitivity:
        run_start_year_sensitivity(args.n_jobs)
        return
    if not args.skip_benchmark:
        run_benchmark(args.quick, args.n_jobs)
    write_summaries()
    if not args.skip_diagnostics:
        D.make_diagnostic_figures(n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()