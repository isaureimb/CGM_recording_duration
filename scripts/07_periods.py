"""How many days are needed per period of the day (night, morning, afternoon, evening)?

For each period (see cgm_days.periods) and each input length k (gap 0), predicts the
period's mean glucose and CV on days 8-12 with:
- population_mean     training mean, no CGM
- direct              the same statistic on the input days (input-period mean or CV)
- calibrated_direct   linear regression on that single statistic
- ridge, 'period'     ridge on the period's CGM features of the input days
- ridge, 'period+day' ridge on the period features + the whole-day features of the same days
on the same frozen outer splits and inner folds as the main benchmark (04_train_models.py).
Each period uses its own eligible sample (period complete on all 12 days).

Writes (aggregated results only, no participant-level data)
- results/stats/period_sample_flow.csv
- results/models/periods_metrics_per_fold.csv
- results/models/periods_summary.csv           (mean and SD over outer test folds)
- results/models/periods_vs_direct.csv         (paired per-fold difference with the direct estimate)
- results/models/periods_vs_ridge.csv          (paired per-fold difference with ridge on 'period')
- figures/periods_error_vs_days.{pdf,png}

Requires scripts/01_prepare_data.py to have been run.

Usage
    uv run python scripts/07_periods.py            # 4 periods x 5 k x 25 outer splits
    uv run python scripts/07_periods.py --quick    # outer repeat 0 only
"""

import argparse
import time

import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed

from src.cgm_days import config as C
from src.cgm_days import models as M
from src.cgm_days import periods as P
from src.cgm_days.data import load_cgm
from src.cgm_days.features import load_features
from src.cgm_days.neural import compare_to_reference

MODELS_DIR = C.RESULTS_DIR / "models"
STATS_DIR = C.RESULTS_DIR / "stats"
BASE_MODELS = {("population_mean", "none"), ("direct", "single"), ("calibrated_direct", "single"), ("ridge", "cgm")}
MODEL_ORDER = ["population_mean", "direct", "calibrated_direct", "ridge (period)", "ridge (period+day)"]


def parse_args() -> argparse.Namespace:
    """
    Define and read the command-line options of the script.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="outer repeat 0 only (5 splits instead of 25)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel workers (one task per period x k x split)")
    return parser.parse_args()


def base_specs(target: str) -> list[M.ModelSpec]:
    """
    Return the model specifications for the population mean, direct, calibrated direct and ridge on
    'cgm' (which corresponds to the period features here).
    """
    return [s for s in M.regression_specs(target) if (s.name, s.feature_set) in BASE_MODELS]


def ridge_specs(target: str) -> list[M.ModelSpec]:
    """
    Return only the ridge specification on the 'cgm' feature set.
    """
    return [s for s in M.regression_specs(target) if (s.name, s.feature_set) == ("ridge", "cgm")]


def run_one(table, period_cols, day_cols, period, k, repeat, fold, test_ids) -> pd.DataFrame:
    """
    Run all models for one (period, k, outer split) and return their test-fold predictions. Ridge is run
    with the period features alone and with the whole-day features added.
    """
    frames = []
    runs = ((base_specs, period_cols, "period"), (ridge_specs, period_cols + day_cols, "period+day"))
    for specs_fn, cols, label in runs:
        out = M.run_split(table, cols, k, 0, repeat, fold, test_ids, specs_fn=specs_fn, with_classification=False)
        pred = pd.concat(out.regression, ignore_index=True)
        pred["feature_set"] = pred["feature_set"].replace({"cgm": label})
        frames.append(pred)
    pred = pd.concat(frames, ignore_index=True)
    # The period is folded into the target name so that the generic metric code groups by it.
    pred["target"] = period + "|" + pred["target"]
    return pred


def split_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Split a combined target name such as 'night|ref_mean' into period and target, and build a model
    label that distinguishes the two ridge feature sets.
    """
    parts = df["target"].str.split("|", n=1, expand=True)
    df = df.assign(period=parts[0], target=parts[1])
    df["model_label"] = df["model"].where(df["model"] != "ridge", "ridge (" + df["feature_set"] + ")")
    return df


def plot_error_vs_days(summary: pd.DataFrame):
    """
    Plot MAE against the number of input days, with one column per period, one row per target and one
    line per model.
    """
    targets = {"ref_mean": "mean glucose MAE (mmol/L)", "ref_cv": "CV MAE (% points)"}
    styles = {"population_mean": dict(color="0.6", linestyle=":"),
              "direct": dict(color="0.4", linestyle="--", marker="o"),
              "calibrated_direct": dict(color="tab:green", marker="o"),
              "ridge (period)": dict(color="tab:blue", marker="o"),
              "ridge (period+day)": dict(color="tab:purple", marker="s")}
    fig, axes = plt.subplots(2, len(P.PERIODS), figsize=(4 * len(P.PERIODS), 7), sharex=True, sharey="row")
    for row, (target, ylabel) in enumerate(targets.items()):
        for col, period in enumerate(P.PERIODS):
            ax = axes[row, col]
            s = summary[(summary["target"] == target) & (summary["period"] == period)]
            for label in MODEL_ORDER:
                g = s[s["model_label"] == label].sort_values("k")
                if len(g):
                    ax.plot(g["k"], g["mae_mean"], label=label, **styles[label])
            ax.set_xticks(C.INPUT_LENGTHS)
            ax.grid(alpha=0.3)
            if row == 0:
                start, end = P.PERIODS[period]
                ax.set_title(f"{period} ({start:02d}-{end:02d} h)")
            if row == 1:
                ax.set_xlabel("input days k")
            if col == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("MAE vs number of input days, per period of the day (mean over outer test folds)")
    fig.tight_layout()
    return fig


def main():
    """
    Run the per-period analysis: build the period feature tables, fit all models in parallel over the
    outer splits, then save the summaries, paired comparisons and figure.
    """
    args = parse_args()
    cgm = load_cgm()
    eligible = P.eligible_participants(cgm)
    flow = P.sample_flow(cgm)
    print(flow.round(1).to_string(index=False))

    start = time.perf_counter()
    tables = {(p, k): P.build_period_table(cgm, p, k, eligible[p], load_features(k, 0))
              for p in P.PERIODS for k in C.INPUT_LENGTHS}
    print(f"period features: {(time.perf_counter() - start) / 60:.1f} min")

    repeats = [0] if args.quick else None
    tasks = [delayed(run_one)(*tables[(p, k)], p, k, r, f, ids)
             for (p, k) in tables for r, f, ids in M.outer_splits(repeats)]
    start = time.perf_counter()
    preds = pd.concat(Parallel(n_jobs=args.n_jobs, verbose=5)(tasks), ignore_index=True)
    print(f"period benchmark: {len(tasks)} tasks, {(time.perf_counter() - start) / 60:.1f} min")

    per_fold = M.fold_metrics(preds, "regression")
    summary = split_target(M.summarise(per_fold))
    vs_direct = split_target(compare_to_reference(per_fold, reference=("direct", "single")))
    vs_ridge = split_target(compare_to_reference(per_fold, reference=("ridge", "period")))

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    flow.to_csv(STATS_DIR / "period_sample_flow.csv", index=False)
    split_target(per_fold).to_csv(MODELS_DIR / "periods_metrics_per_fold.csv", index=False)
    summary.to_csv(MODELS_DIR / "periods_summary.csv", index=False)
    vs_direct.to_csv(MODELS_DIR / "periods_vs_direct.csv", index=False)
    vs_ridge.to_csv(MODELS_DIR / "periods_vs_ridge.csv", index=False)
    fig = plot_error_vs_days(summary)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES_DIR / f"periods_error_vs_days.{ext}", dpi=200, bbox_inches="tight")

    pd.set_option("display.width", 200)
    for target in ("ref_mean", "ref_cv"):
        print(f"\nMAE, {target} (mean over outer test folds)")
        s = summary[summary["target"] == target]
        print(s.pivot_table(index=["period", "model_label"], columns="k", values="mae_mean").round(3))


if __name__ == "__main__":
    main()