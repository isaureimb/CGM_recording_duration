"""Validation and learning curves to diagnose over- and under-fitting."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from . import config as C
from . import models as M

FEATURE_SET = "cgm+covariates"
WINDOWS = ((1, 0), (7, 0))
DIAGNOSTIC_REPEAT = 0
SWEEPS = {
    "ridge": ("alpha", np.logspace(-3, 5, 17)),
    "lightgbm": ("n_estimators", np.array([10, 25, 50, 100, 200, 400, 800, 1600])),
}
SWEEP_FIXED = {"lightgbm": {"model__regressor__num_leaves": 4}}
TRAIN_FRACTIONS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
LEARNING_MODELS = ("calibrated_direct", "ridge", "lightgbm")
TARGET_LABELS = {"ref_mean": "mean glucose MAE (mmol/L)", "ref_cv": "glucose CV MAE (%)"}

# Reference categorical palette (slots 1-3) + neutral for baselines; see the dataviz skill.
WINDOW_COLORS = {1: "#2a78d6", 7: "#eb6834"}
MODEL_COLORS = {"calibrated_direct": "#1baf7a", "ridge": "#2a78d6", "lightgbm": "#eb6834", "direct": "#7a7974"}
INK, MUTED = "#0b0b0b", "#52514e"


def get_spec(target: str, name: str, feature_set: str = FEATURE_SET) -> M.ModelSpec:
    """The benchmark's ModelSpec for (target, model name, feature set).

    direct and calibrated_direct always use the 'single' feature set.
    """
    fs = "single" if name in ("direct", "calibrated_direct") else feature_set
    return next(s for s in M.regression_specs(target) if s.name == name and s.feature_set == fs)


def _fold_data(k: int, gap: int, target: str, cols_for: str):
    """Yield (fold, X_train, y_train, X_test, y_test) for the five outer folds of repeat 0.

    Reads the window table with models.load_window.
    """
    table, cgm_cols = M.load_window(k, gap)
    cols = M.feature_columns(cols_for, target, cgm_cols)
    for repeat, fold, test_ids in M.outer_splits([DIAGNOSTIC_REPEAT]):
        is_test = table.index.isin(test_ids)
        yield fold, table.loc[~is_test, cols], table.loc[~is_test, target], table.loc[is_test, cols], \
            table.loc[is_test, target]


def _train_test_mae(model, X_tr, y_tr, X_te, y_te) -> tuple[float, float]:
    """Fit `model` and return its MAE on the training data and on the test data."""
    model.fit(X_tr, y_tr)
    return mean_absolute_error(y_tr, model.predict(X_tr)), mean_absolute_error(y_te, model.predict(X_te))


# --------------------------------------------------------------------------- validation curves

def _sweep_one(k: int, gap: int, target: str, name: str) -> pd.DataFrame:
    """Train and validation MAE for each value of the swept parameter, per outer fold.

    Other hyper-parameters are fixed (SWEEP_FIXED); ref_cv is modelled on the log scale.

    Returns:
        DataFrame: one row per (fold, parameter value).
    """
    spec = get_spec(target, name)
    param, values = SWEEPS[name]
    fixed = SWEEP_FIXED.get(name, {}) | {"model__log_target": target == "ref_cv"}
    rows = []
    for fold, X_tr, y_tr, X_te, y_te in _fold_data(k, gap, target, FEATURE_SET):
        for value in values:
            model = clone(spec.estimator).set_params(**fixed, **{f"model__regressor__{param}": value.item()})
            train_mae, val_mae = _train_test_mae(model, X_tr, y_tr, X_te, y_te)
            rows.append({"k": k, "gap": gap, "target": target, "model": name, "param": param,
                         "value": value.item(), "fold": fold, "train_mae": train_mae, "val_mae": val_mae})
    return pd.DataFrame(rows)


def validation_curves(n_jobs: int = -1) -> pd.DataFrame:
    """Validation curves of all (window, target, model) combinations, in parallel.

    Returns:
        DataFrame: concatenated output of _sweep_one.
    """
    jobs = [delayed(_sweep_one)(k, gap, target, name)
            for k, gap in WINDOWS for target in M.REGRESSION_TARGETS for name in SWEEPS]
    return pd.concat(Parallel(n_jobs=n_jobs)(jobs), ignore_index=True)


# --------------------------------------------------------------------------- learning curves

def _learning_one(k: int, gap: int, target: str, name: str) -> pd.DataFrame:
    """Test MAE when the model is trained on growing random subsets of the training participants.

    For each fraction in TRAIN_FRACTIONS, hyper-parameters are re-tuned by inner CV
    on the subset only, and the model is evaluated on the full test fold.

    Returns:
        DataFrame: one row per (fold, fraction).
    """
    spec = get_spec(target, name)
    rows = []
    for fold, X_tr, y_tr, X_te, y_te in _fold_data(k, gap, target, spec.feature_set):
        rng = np.random.default_rng(M.SEED + fold)
        order = rng.permutation(len(X_tr))
        for frac in TRAIN_FRACTIONS:
            idx = order[: int(round(frac * len(X_tr)))]
            X_sub, y_sub = X_tr.iloc[idx], y_tr.iloc[idx]
            model, _, _ = M.fit_select(spec, X_sub, y_sub, M.inner_folds(len(X_sub)), M.REGRESSION_SCORING)
            rows.append({"k": k, "gap": gap, "target": target, "model": name, "fraction": frac,
                         "n_train": len(idx), "fold": fold,
                         "train_mae": mean_absolute_error(y_sub, model.predict(X_sub)),
                         "val_mae": mean_absolute_error(y_te, model.predict(X_te))})
    return pd.DataFrame(rows)


def learning_curves(n_jobs: int = -1) -> pd.DataFrame:
    """Learning curves of all (window, target, model) combinations, in parallel.

    Returns:
        DataFrame: concatenated output of _learning_one.
    """
    jobs = [delayed(_learning_one)(k, gap, target, name)
            for k, gap in WINDOWS for target in M.REGRESSION_TARGETS for name in LEARNING_MODELS]
    return pd.concat(Parallel(n_jobs=n_jobs)(jobs), ignore_index=True)


def direct_mae(k: int, gap: int, target: str) -> float:
    """MAE of the direct estimate over all participants (it uses no training data).

    Drawn as a horizontal reference line in the learning curves.
    """
    table, _ = M.load_window(k, gap)
    return mean_absolute_error(table[target], table[M.DIRECT_FEATURE[target]])


# --------------------------------------------------------------------------- plotting

def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    """Apply the common axis style (labels, title, grid, light spines)."""
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.grid(True, color="#e4e3df", linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")


def _mean_sd(df: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """Mean and SD of column `y` over folds, for each value of `x`."""
    return df.groupby(x)[y].agg(["mean", "std"]).reset_index()


def plot_validation_curves(curves: pd.DataFrame, path_stem) -> None:
    """Plot the validation curves: 2 x 2 grid (target x model).

    Training MAE dashed, validation MAE solid with a +/- 1 SD band over folds, for
    k = 1 and k = 7. Saved as <path_stem>.pdf and .png.
    """
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True)
    for i, target in enumerate(M.REGRESSION_TARGETS):
        for j, name in enumerate(SWEEPS):
            ax = axes[i, j]
            sub = curves[(curves["target"] == target) & (curves["model"] == name)]
            for k, _ in WINDOWS:
                color = WINDOW_COLORS[k]
                for col, style, label in (("val_mae", "-", "validation"), ("train_mae", "--", "train")):
                    s = _mean_sd(sub[sub["k"] == k], "value", col)
                    ax.plot(s["value"], s["mean"], style, color=color, lw=2, marker="o" if col == "val_mae" else None,
                            ms=4, label=f"k={k} {label}")
                    if col == "val_mae":
                        ax.fill_between(s["value"], s["mean"] - s["std"], s["mean"] + s["std"], color=color,
                                        alpha=0.12, lw=0)
            ax.set_xscale("log")
            xlabel = "ridge alpha (regularisation strength)" if name == "ridge" else "boosting rounds (4 leaves)"
            _style(ax, xlabel, TARGET_LABELS[target], f"{name}: {target}")
            ax.legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle("Validation curves (repeat 0 outer folds, gap 0, cgm+covariates; band = ±1 SD over folds)",
                 fontsize=10, color=INK)
    _save(fig, path_stem)


def plot_learning_curves(curves: pd.DataFrame, path_stem) -> None:
    """Plot the learning curves: 2 x 2 grid (window x target).

    Test MAE versus number of training participants for each model, with the
    direct estimate as a dotted reference line. Saved as <path_stem>.pdf and .png.
    """
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True)
    for i, (k, gap) in enumerate(WINDOWS):
        for j, target in enumerate(M.REGRESSION_TARGETS):
            ax = axes[i, j]
            sub = curves[(curves["k"] == k) & (curves["target"] == target)]
            for name in LEARNING_MODELS:
                model_sub = sub[sub["model"] == name]
                s = _mean_sd(model_sub, "fraction", "val_mae")
                s["n_train"] = model_sub.groupby("fraction")["n_train"].mean().to_numpy()
                color = MODEL_COLORS[name]
                ax.plot(s["n_train"], s["mean"], "-o", color=color, lw=2, ms=4, label=name)
                ax.fill_between(s["n_train"], s["mean"] - s["std"], s["mean"] + s["std"], color=color, alpha=0.12,
                                lw=0)
            ax.axhline(direct_mae(k, gap, target), color=MODEL_COLORS["direct"], lw=1.5, ls=":", label="direct")
            _style(ax, "training participants", TARGET_LABELS[target], f"k={k}, gap={gap}: {target}")
    # One shared legend below the panels, so it never covers the direct reference line.
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=len(LEARNING_MODELS) + 1,
               fontsize=8, frameon=False)
    fig.suptitle("Learning curves: outer-test MAE vs training-set size (repeat 0, cgm+covariates)",
                 fontsize=10, color=INK)
    _save(fig, path_stem)


def _save(fig, path_stem) -> None:
    """Save `fig` as <path_stem>.pdf and <path_stem>.png, then close it."""
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200)
    plt.close(fig)


def make_diagnostic_figures(n_jobs: int = -1) -> None:
    """Compute both diagnostics, then save their tables and figures.

    Tables: results/models/validation_curves.csv and learning_curves.csv.
    Figures: figures/models_validation_curves.* and figures/models_learning_curves.*.

    Parameters:
        n_jobs (int): number of parallel processes (-1 = all cores).
    """
    out_dir = C.RESULTS_DIR / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    val = validation_curves(n_jobs)
    val.to_csv(out_dir / "validation_curves.csv", index=False)
    plot_validation_curves(val, C.FIGURES_DIR / "models_validation_curves")
    learn = learning_curves(n_jobs)
    learn.to_csv(out_dir / "learning_curves.csv", index=False)
    plot_learning_curves(learn, C.FIGURES_DIR / "models_learning_curves")