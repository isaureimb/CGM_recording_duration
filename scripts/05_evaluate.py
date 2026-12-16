"""Evaluate out-of-fold predictions: error-vs-days curves, prediction-error analysis, split
consistency, minimum-days table and high-CV classification.

Usage: uv run python scripts/05_evaluate.py [--pred-dir DIR] [--hparams CSV] [--fig-dir DIR] [--out-dir DIR]
                                           [--n-boot N] [--summary PATH]

Reads results/predictions/{regression,classification}.parquet and writes
figures/eval_*.{pdf,png} and results/evaluation/*.{csv,tex}, and prints a markdown summary (key
findings with exact numbers + an index of every output); `--summary PATH` also saves it to a file.

Model selection never looks at test folds. The primary learned model is declared
a priori (`evaluation.PRIMARY`: ridge on CGM features; `PRIMARY_CLF`: L2 logistic
on CGM features). In addition, an "Inner-CV selected" method takes, in each outer
split, the learned model with the best inner-CV score (results/models/hparams.csv).
All other models are reported as secondary comparisons.
"""

import argparse
import ast
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import precision_recall_curve, roc_curve

from src.cgm_days import config as C
from src.cgm_days import evaluation as E
from src.cgm_days.data import load_cgm, load_participants
from src.cgm_days.features import load_features, load_targets
from src.cgm_days.stats import COL_WIDTH, apply_paper_style, k_colors

BY = ["target", "model", "feature_set", "k", "gap"]
TARGETS = ["ref_mean", "ref_cv"]
FULL_WIDTH = 7.0
SHOWCASE_K = (1, 7)                 # input lengths shown in per-participant figures
TOP_FRACS = (0.05, 0.10)            # "top x% participants" for error concentration
HIGH_ERROR_FRAC = 0.10              # definition of high-error participants
TRIM_FRACS = (0.0, 0.01, 0.02, 0.05, 0.10)
REL_TOL = 0.10                      # minimum days: MAE within 10% of the 7-day MAE
# Minimum days: absolute accuracy targets. 0.2 mmol/L of mean glucose is ~0.09
# percentage points of GMI (GMI% = 3.31 + 0.02392 * mg/dL), below HbA1c assay
# precision; 2 CV points is ~0.5 between-participant SD of reference CV and
# small against the 36% instability threshold.
ABS_THRESHOLDS = {"ref_mean": 0.2, "ref_cv": 2.0}
DISEASES_GLUCOSE = {"type_two_diabetes", "gestational_diabetes", "metabolic_disease"}


@dataclass
class Report:
    """Collects artefacts (path, one-line takeaway) and key findings for the summary."""
    fig_dir: Path
    out_dir: Path
    artefacts: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def figure(self, fig, name: str, takeaway: str):
        """
        Save a figure through E.save_figure and record its path and one-line takeaway for the summary.
        """
        paths = E.save_figure(fig, name, self.fig_dir)
        self.artefacts.append((paths[0].with_suffix(".{pdf,png}"), takeaway))

    def table(self, df: pd.DataFrame, name: str, takeaway: str, float_format: str = "%.4g"):
        """
        Save a DataFrame as CSV in the output folder and record its path and takeaway.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{name}.csv"
        df.to_csv(path, index=False, float_format=float_format)
        self.artefacts.append((path, takeaway))

    def latex(self, df: pd.DataFrame, name: str, caption: str, label: str, takeaway: str, col_format=None):
        """
        Write a DataFrame as a LaTeX table in the output folder and record its path and takeaway. The
        folder is not created here, so it must already exist.
        """
        path = self.out_dir / f"{name}.tex"
        path.write_text(E.to_latex_table(df, caption, label, col_format))
        self.artefacts.append((path, takeaway))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_predictions(pred_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Load the regression predictions and, if the file exists, the classification predictions (otherwise
    None).
    """
    reg = pd.read_parquet(pred_dir / "regression.parquet")
    clf_path = pred_dir / "classification.parquet"
    clf = pd.read_parquet(clf_path) if clf_path.exists() else None
    return reg, clf


def completeness(reg: pd.DataFrame) -> list[str]:
    """
    Return one readable line per target and method, saying whether all windows and repeats are present,
    with the range of rows per window.
    """
    lines = []
    expected = set(C.all_windows())
    for (t, m, fs), g in reg.groupby(["target", "model", "feature_set"]):
        windows = set(g[["k", "gap"]].drop_duplicates().itertuples(index=False, name=None))
        n_rows = g.groupby(["k", "gap"]).size()
        status = "complete" if windows == expected and g["repeat"].nunique() == C.N_REPEATS else "INCOMPLETE"
        lines.append(f"{t} / {E.method_label(m, fs)}: {len(windows)}/{len(expected)} windows, "
                     f"{g['repeat'].nunique()} repeats, rows per window {n_rows.min()}-{n_rows.max()} ({status})")
    return lines


def add_inner_cv_selection(reg: pd.DataFrame, clf: pd.DataFrame | None, hparams: pd.DataFrame, rep: Report):
    """
    Append the 'Inner-CV selected' method to the regression and classification predictions, and save how
    often each learned model was chosen.
    """
    reg_sel, reg_choice = E.inner_cv_selection(reg, hparams[hparams["task"] == "regression"])
    reg, choices = pd.concat([reg, reg_sel], ignore_index=True), [reg_choice]
    if clf is not None:
        clf_sel, clf_choice = E.inner_cv_selection(clf, hparams[hparams["task"] == "classification"])
        clf = pd.concat([clf, clf_sel], ignore_index=True)
        choices.append(clf_choice)
    counts = (pd.concat(choices).groupby(["target", "k", "gap", "model", "feature_set"]).size()
              .rename("n_outer_splits").reset_index())
    rep.table(counts, "inner_cv_selection", "Which learned method the inner CV selected in each outer split "
              "(counts per target x window); defines the 'Inner-CV selected' method.")
    return reg, clf


def participant_attributes() -> pd.DataFrame:
    """
    Build one row per participant with the characteristics used to describe high-error participants:
    covariates, diagnosis flags, reference-period glucose statistics and coverage, and targets.
    """
    p = load_participants()
    cgm = load_cgm()
    ref = cgm[cgm["day"].isin(C.REF_DAYS)].groupby("user_id")["glucose"]
    dx = p["diagnosed_diseases"].map(lambda s: set(ast.literal_eval(s)) if isinstance(s, str) else set())
    out = pd.DataFrame({
        "user_id": p["user_id"], "age": p["age"], "bmi": p["bmi"], "is_female": p["is_female"],
        "any_diagnosis": dx.map(bool).astype(float),
        "glucose_related_diagnosis": dx.map(lambda d: bool(d & DISEASES_GLUCOSE)).astype(float),
    })
    ref_stats = pd.DataFrame({
        "ref_pct_above_7_8": ref.apply(lambda g: 100 * (g > 7.8).mean()),
        "ref_pct_above_10": ref.apply(lambda g: 100 * (g > 10.0).mean()),
        "ref_max": ref.max(),
        "ref_coverage": ref.size() / (len(C.REF_DAYS) * C.BINS_PER_DAY),
    }).reset_index()
    return out.merge(ref_stats, on="user_id").merge(load_targets(), on="user_id")


def window_attributes(k: int, gap: int = 0) -> pd.DataFrame:
    """
    Return the attributes of the input window (k, gap) per participant: coverage, absolute shift between
    input and reference (mean and CV), and input time above 10 mmol/L.
    """
    f = load_features(k, gap).merge(load_targets(), on="user_id")
    return pd.DataFrame({"user_id": f["user_id"], "input_coverage": f["coverage"],
                         "abs_shift_mean": (f["mean"] - f["ref_mean"]).abs(),
                         "abs_shift_cv": (f["cv"] - f["ref_cv"]).abs(),
                         "input_pct_above_10": f["pct_above_10"]})


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def dodge(i: int, n: int, width: float = 0.35) -> float:
    """
    Return the horizontal offset of the i-th of n series, so that their error bars do not overlap.
    """
    return 0.0 if n == 1 else (i - (n - 1) / 2) * width / (n - 1)


def plot_ci_lines(ax, df: pd.DataFrame, x: str, y: str, methods, dodge_width: float = 0.35):
    """
    Draw one line per method with 95% CI error bars, using the columns y, y_lo and y_hi. Methods without
    data are skipped.
    """
    for i, (m, fs) in enumerate(methods):
        d = df[(df["model"] == m) & (df["feature_set"] == fs)].sort_values(x)
        if d.empty:
            continue
        st = E.method_style(m, fs)
        xs = d[x] + dodge(i, len(methods), dodge_width)
        ax.errorbar(xs, d[y], yerr=[d[y] - d[f"{y}_lo"], d[f"{y}_hi"] - d[y]], color=st["color"],
                    marker=st["marker"] or None, linestyle=st["linestyle"], label=st["label"],
                    capsize=1.5, elinewidth=0.7, markersize=3)


def legend_below(fig, axes, ncol: int = 2, markerscale: float = 1.0):
    """
    Add a single legend without duplicate labels, centred below the figure.
    """
    handles, labels = {}, []
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in handles:
                handles[l] = h
                labels.append(l)
    fig.legend([handles[l] for l in labels], labels, loc="upper center", ncol=ncol,
               bbox_to_anchor=(0.5, 0.0), frameon=False, markerscale=markerscale)


def panel_title(ax, text: str):
    """
    Set a small, left-aligned panel title.
    """
    ax.set_title(text, fontsize=7.5, loc="left")


def shared_labels(fig, xlabel: str, ylabel: str):
    """
    Set one x label and one y label for a grid of panels with shared axes.
    """
    fig.supxlabel(xlabel, fontsize=7.5)
    fig.supylabel(ylabel, fontsize=7.5)


def per_participant(reg: pd.DataFrame, target: str, method, k: int, gap: int = 0) -> pd.DataFrame:
    """
    Return the observed and predicted values per participant for one method and window, averaged over
    repeats.
    """
    m, fs = method
    d = reg[(reg["target"] == target) & (reg["model"] == m) & (reg["feature_set"] == fs)
            & (reg["k"] == k) & (reg["gap"] == gap)]
    return d.groupby("user_id", as_index=False)[["y_true", "y_pred"]].mean()


# ---------------------------------------------------------------------------
# 1-2. Regression metrics, error-vs-days and gap curves
# ---------------------------------------------------------------------------

# Paired comparisons saved with the regression metrics: column suffix -> reference method.
REFERENCES = {"": E.BASELINE, "_vs_cal": ("calibrated_direct", "single")}


def regression_summary(reg: pd.DataFrame, boot: E.Bootstrap, rep: Report):
    """
    Compute all regression metrics with participant-bootstrap CIs, plus paired MAE and RMSE differences
    with the direct and calibrated direct estimates. Save the table and return the point estimates,
    bootstrap replicates and summary.
    """
    point = E.grouped_regression_metrics(reg, BY)
    boot_df = E.bootstrap_regression(reg, BY, boot)
    summary = E.add_ci(point, boot_df, BY, E.REGRESSION_METRICS)
    for suffix, method in REFERENCES.items():
        ref = dict(zip(E.METHOD_COLS, method))
        for metric in ("mae", "rmse"):
            diff = E.paired_difference(boot_df, point, BY, E.METHOD_COLS, ref, metric=metric)
            summary = summary.merge(diff.rename(columns=lambda c: c if c in BY else f"{metric}_{c}{suffix}"),
                                    on=BY, how="left")
    rep.table(summary, "regression_metrics",
              "All regression metrics (MAE, RMSE, bias, LoA, R2, r, CCC) with 95% participant-bootstrap CIs and "
              "paired MAE/RMSE differences (CI, bootstrap p) vs the direct estimate (mae_diff*) and vs the "
              "calibrated direct estimate (*_vs_cal), for every target x method x window.")
    return point, boot_df, summary


def fig_metric_vs_days(summary: pd.DataFrame, methods, metric: str, name: str, takeaway: str, horizontal: bool = False):
    """
    Plot a metric with its 95% CI against the input length at gap 0, one panel per target. The
    population mean does not depend on k and is drawn as a horizontal line. Return (fig, name,
    takeaway).
    """
    if horizontal:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    else:
        fig, axes = plt.subplots(2, 1, figsize=(COL_WIDTH, 4.4), sharex=True)

    curve_methods = [m for m in methods if m[0] != "population_mean"]
    for ax, t in zip(axes, TARGETS):
        d = summary[(summary["target"] == t) & (summary["gap"] == 0)]
        pop = d[d["model"] == "population_mean"]
        if not pop.empty:
            st = E.method_style("population_mean", "none")
            ax.axhline(pop[metric].mean(), color=st["color"], linestyle=st["linestyle"], label=st["label"],
                       linewidth=1)
        plot_ci_lines(ax, d, "k", metric, curve_methods, dodge_width=0.5)
        ax.set_ylabel(f"{metric.upper() if metric != 'bias' else 'Bias'} ({E.TARGET_UNITS[t]})")
        panel_title(ax, f"{'ab'[TARGETS.index(t)]}) {E.TARGET_LABELS[t]}")
        if metric == "mae":
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color="black", linewidth=0.6)
        if horizontal:
            ax.set_xlabel("Input length k (days)")
            ax.set_xticks(C.INPUT_LENGTHS)

    if not horizontal:
        axes[-1].set_xlabel("Input length k (days immediately before the reference period)")
        axes[-1].set_xticks(C.INPUT_LENGTHS)

    legend_below(fig, axes)
    fig.tight_layout()
    return fig, name, takeaway


def headline(methods, chosen) -> list:
    """
    Keep only the methods shown in the main figures, preserving their order.
    """
    return [m for m in methods if m in chosen]


def fig_error_vs_days(summary: pd.DataFrame, methods, rep: Report):
    """
    Deliverable 1: save the figures of MAE (main methods, then all methods) and bias against the number
    of input days at gap 0.
    """
    rep.figure(*fig_metric_vs_days(
        summary, headline(methods, E.HEADLINE), "mae", "eval_error_vs_days",
        "MAE vs number of input days (gap 0) with 95% CIs: baselines, primary and inner-CV selected model; the "
        "grey dotted line is the population-mean (no-CGM) baseline."))
    rep.figure(*fig_metric_vs_days(
        summary, methods, "mae", "eval_error_vs_days_all",
        "Same as eval_error_vs_days with every model and feature set (appendix)."))
    rep.figure(*fig_metric_vs_days(
        summary, headline(methods, E.HEADLINE), "bias", "eval_bias_vs_days",
        "Bias (prediction - observed) vs number of input days (gap 0): the direct estimate under-estimates mean "
        "glucose and over-estimates CV (slow upward glucose drift and study-day 1/2/5/6 morning spikes, see "
        "stats outputs); fitted methods remove the bias."))
    rep.figure(*fig_metric_vs_days(
        summary, headline(methods, E.HEADLINE), "mae", "eval_error_vs_days_readme",
        "Horizontal version for README.", horizontal=True))


def fig_gap_curves(summary: pd.DataFrame, rep: Report):
    """
    Plot MAE against the gap before the reference period, with one line per k, for the direct estimate
    and the primary model.
    """
    methods = [E.BASELINE, E.PRIMARY]
    fig, axes = plt.subplots(2, 2, figsize=(COL_WIDTH, 3.6), sharex=True, sharey="row")
    colors = k_colors()
    for i, t in enumerate(TARGETS):
        for j, (m, fs) in enumerate(methods):
            ax = axes[i, j]
            d = summary[(summary["target"] == t) & (summary["model"] == m) & (summary["feature_set"] == fs)]
            for k in C.INPUT_LENGTHS:
                dk = d[d["k"] == k].sort_values("gap")
                ax.plot(dk["gap"], dk["mae"], marker="o", color=colors[k], label=f"k = {k}", markersize=2.5)
                ax.fill_between(dk["gap"], dk["mae_lo"], dk["mae_hi"], color=colors[k], alpha=0.15, linewidth=0)
            panel_title(ax, f"{'abcd'[2 * i + j]}) {E.method_label(m, fs)}")
            if j == 0:
                ax.set_ylabel(f"MAE, {E.TARGET_LABELS[t]}\n({E.TARGET_UNITS[t]})")
    for ax in axes[-1]:
        ax.set_xticks(range(0, 7))
    fig.supxlabel("Gap g between input window and reference period (days)", fontsize=7.5)
    legend_below(fig, axes, ncol=5)
    fig.tight_layout()
    rep.figure(fig, "eval_gap_curves", "MAE vs gap g between input window and reference period, one line per k "
               "(shaded: 95% CI); direct estimate vs primary model.")


def fig_agreement(reg: pd.DataFrame, target: str, rep: Report):
    """
    Save observed-versus-predicted and Bland-Altman plots for one target, comparing the direct estimate
    and the primary model at k = 1 and 7.
    """
    methods = [E.BASELINE, E.PRIMARY]
    unit = E.TARGET_UNITS[target]
    for kind in ("scatter", "bland_altman"):
        fig, axes = plt.subplots(2, 2, figsize=(COL_WIDTH, 3.5), sharex=True, sharey=True)
        for i, k in enumerate(SHOWCASE_K):
            for j, method in enumerate(methods):
                ax, d = axes[i, j], per_participant(reg, target, method, k)
                st = E.method_style(*method)
                met = E.regression_metrics(d["y_true"], d["y_pred"])
                if kind == "scatter":
                    ax.scatter(d["y_true"], d["y_pred"], s=3, alpha=0.5, color=st["color"], linewidths=0)
                    lims = np.percentile(np.r_[d["y_true"], d["y_pred"]], [0, 100])
                    ax.plot(lims, lims, color="black", linewidth=0.7)
                    text = f"MAE {met['mae']:.2f}\nCCC {met['ccc']:.2f}"
                else:
                    avg, diff = (d["y_true"] + d["y_pred"]) / 2, d["y_pred"] - d["y_true"]
                    ax.scatter(avg, diff, s=3, alpha=0.5, color=st["color"], linewidths=0)
                    for v, ls in ((met["bias"], "-"), (met["loa_low"], "--"), (met["loa_high"], "--")):
                        ax.axhline(v, color="black", linewidth=0.7, linestyle=ls)
                    text = f"bias {met['bias']:+.2f}\nLoA [{met['loa_low']:.2f}, {met['loa_high']:.2f}]"
                ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", fontsize=6)
                panel_title(ax, f"{'abcd'[2 * i + j]}) {E.method_label(*method)}, k = {k}")
        if kind == "scatter":
            shared_labels(fig, f"Observed reference {E.TARGET_NOUNS[target]} ({unit})",
                          f"Predicted ({unit})")
            takeaway = "Observed vs predicted (repeat-averaged) with identity line, direct vs primary, k = 1 and 7."
        else:
            shared_labels(fig, f"Mean of observed and predicted {E.TARGET_NOUNS[target]} ({unit})",
                          f"Predicted - observed ({unit})")
            takeaway = "Bland-Altman plots (bias and 95% limits of agreement), direct vs primary, k = 1 and 7."
        fig.tight_layout()
        rep.figure(fig, f"eval_{kind}_{target}", f"{E.TARGET_LABELS[target]}: {takeaway}")


def main_table(summary: pd.DataFrame, methods, rep: Report):
    """
    Write the main LaTeX results table: MAE with 95% CI for each method at k = 1, 3 and 7 (gap 0), for
    both targets.
    """
    ks = [1, 3, 7]
    rows = []
    for t in TARGETS:
        for m, fs in methods:
            d = summary[(summary["target"] == t) & (summary["model"] == m) & (summary["feature_set"] == fs)
                        & (summary["gap"] == 0)].set_index("k")
            if d.empty:
                continue
            digits = 2 if t == "ref_mean" else 1
            row = {"Target": f"{E.TARGET_LABELS[t]} ({E.TARGET_UNITS[t]})", "Method": E.method_label(m, fs)}
            for k in ks:
                row[f"k={k}"] = E.format_ci(*d.loc[k, ["mae", "mae_lo", "mae_hi"]], digits=digits)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.loc[df["Target"].duplicated(), "Target"] = ""
    rep.latex(df, "table_mae_by_k", "MAE [95\\% participant-bootstrap CI] of the reference-period estimate "
              "by number of input days (gap 0), pooled over 5 repeats of 5-fold CV.", "tab:mae_by_k",
              "LaTeX table of MAE [CI] at k = 1, 3, 7 for every method (main results table).", "llccc")


# ---------------------------------------------------------------------------
# 4. Error concentration and high-error participants
# ---------------------------------------------------------------------------

def concentration_table(pe: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the share of total absolute and squared error carried by the top 5% and 10% of participants,
    and the Gini coefficient of absolute error.
    """
    rows = []
    for key, g in pe.groupby(["target", "model", "feature_set", "k"]):
        row = dict(zip(["target", "model", "feature_set", "k"], key))
        for frac in TOP_FRACS:
            row[f"abs_top{int(frac * 100)}"] = E.top_share(g["abs_error"], frac)
            row[f"sq_top{int(frac * 100)}"] = E.top_share(g["sq_error"], frac)
        row["gini_abs"] = E.gini(g["abs_error"])
        rows.append(row)
    return pd.DataFrame(rows)


def overlap_table(pe: pd.DataFrame) -> pd.DataFrame:
    """
    Check whether the direct estimate and each model fail on the same participants, using the Jaccard
    index of their top-10% error sets and the Spearman correlation of absolute errors.
    """
    rows = []
    for (t, k), g in pe.groupby(["target", "k"]):
        wide = g.pivot_table(index="user_id", columns=["model", "feature_set"], values="abs_error")
        base = wide[E.BASELINE]
        for m, fs in wide.columns:
            if (m, fs) == E.BASELINE:
                continue
            other = wide[(m, fs)]
            rows.append({"target": t, "k": k, "model": m, "feature_set": fs,
                         "jaccard_top10": E.jaccard(E.top_set(base, HIGH_ERROR_FRAC), E.top_set(other, HIGH_ERROR_FRAC)),
                         "spearman_abs_error": sps.spearmanr(base, other).statistic})
    return pd.DataFrame(rows)


def persistence_table(pe: pd.DataFrame) -> pd.DataFrame:
    """
    Check whether high-error participants stay the same across input lengths, by comparing each k with k
    = 7 for the same method.
    """
    rows = []
    for (t, m, fs), g in pe.groupby(["target", "model", "feature_set"]):
        wide = g.pivot_table(index="user_id", columns="k", values="abs_error")
        top7 = E.top_set(wide[7], HIGH_ERROR_FRAC)
        for k in wide.columns:
            rows.append({"target": t, "model": m, "feature_set": fs, "k": k,
                         "jaccard_top10_vs_k7": E.jaccard(E.top_set(wide[k], HIGH_ERROR_FRAC), top7),
                         "spearman_vs_k7": sps.spearmanr(wide[k], wide[7]).statistic})
    return pd.DataFrame(rows)


def fig_lorenz(pe: pd.DataFrame, rep: Report):
    """
    Plot Lorenz-style curves showing the share of total absolute error against the share of
    participants, for the direct estimate and the primary model at k = 1 and 7.
    """
    fig, axes = plt.subplots(1, 2, figsize=(COL_WIDTH, 1.9), sharey=True)
    for ax, t in zip(axes, TARGETS):
        for method in (E.BASELINE, E.PRIMARY):
            st = E.method_style(*method)
            for k, ls in zip(SHOWCASE_K, (":", "-")):
                d = pe[(pe["target"] == t) & (pe["model"] == method[0]) & (pe["feature_set"] == method[1])
                       & (pe["k"] == k)]
                x, y = E.lorenz_curve(d["abs_error"])
                ax.plot(100 * x, 100 * y, color=st["color"], linestyle=ls, label=f"{st['label']}, k = {k}")
        ax.plot([0, 100], [0, 100], color="#AAAAAA", linewidth=0.6)
        ax.axvline(100 * HIGH_ERROR_FRAC, color="#AAAAAA", linewidth=0.6, linestyle="--")
        panel_title(ax, f"{'ab'[TARGETS.index(t)]}) {E.TARGET_LABELS[t]}")
    axes[0].set_ylabel("Share of total |error| (%)")
    fig.supxlabel("Share of participants, largest error first (%)", fontsize=7.5)
    legend_below(fig, axes)
    fig.tight_layout()
    rep.figure(fig, "eval_error_concentration", "Share of total absolute error vs share of participants (sorted by "
               "error); the dashed line marks the top 10%.")


def fig_error_overlap(pe: pd.DataFrame, k: int, rep: Report):
    """
    Scatter the per-participant absolute error of the direct estimate against that of the primary model
    (log scales), highlighting the top-10% participants of each.
    """
    fig, axes = plt.subplots(1, 2, figsize=(COL_WIDTH, 2.0))
    groups = (("Rest", "#BBBBBB", 2), (f"Top {HIGH_ERROR_FRAC:.0%}: direct only", E.MODEL_COLORS["direct"], 4),
              (f"Top {HIGH_ERROR_FRAC:.0%}: model only", E.MODEL_COLORS[E.PRIMARY[0]], 4),
              (f"Top {HIGH_ERROR_FRAC:.0%}: both", "#000000", 5))
    for ax, t in zip(axes, TARGETS):
        g = pe[(pe["target"] == t) & (pe["k"] == k)]
        wide = g.pivot_table(index="user_id", columns=["model", "feature_set"], values="abs_error")
        x, y = wide[E.BASELINE], wide[E.PRIMARY]
        in_x = x.index.isin(E.top_set(x, HIGH_ERROR_FRAC))
        in_y = x.index.isin(E.top_set(y, HIGH_ERROR_FRAC))
        for mask, (label, color, size) in zip((~in_x & ~in_y, in_x & ~in_y, ~in_x & in_y, in_x & in_y), groups):
            ax.scatter(x[mask], y[mask], s=size, color=color, linewidths=0, label=label)
        floor = np.percentile(np.r_[x, y], 1)
        lim = [floor, max(x.max(), y.max()) * 1.2]
        ax.plot(lim, lim, color="black", linewidth=0.6)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
        ax.set_xlabel(f"Direct ({E.TARGET_UNITS[t]})")
        ax.set_ylabel(f"{E.method_label(*E.PRIMARY)} ({E.TARGET_UNITS[t]})")
        panel_title(ax, f"{'ab'[TARGETS.index(t)]}) {E.TARGET_LABELS[t]}, k = {k}")
    fig.suptitle("Per-participant |error| (log scale)", fontsize=7.5)
    legend_below(fig, axes)
    fig.tight_layout()
    rep.figure(fig, f"eval_error_overlap_k{k}", f"Per-participant |error| (repeat-averaged, log scale), direct vs "
               f"primary at k = {k}, top-{HIGH_ERROR_FRAC:.0%} participants of each method highlighted.")


def characterise_high_error(pe: pd.DataFrame, attrs: pd.DataFrame) -> pd.DataFrame:
    """
    Compare the top-10% error participants with the rest on clinical and recording variables, for the
    direct estimate and the primary model at k = 1 and 7.
    """
    variables = ["ref_mean", "ref_cv", "ref_pct_above_7_8", "ref_pct_above_10", "ref_max", "bmi", "age",
                 "is_female", "any_diagnosis", "glucose_related_diagnosis", "ref_coverage", "input_coverage",
                 "abs_shift_mean", "abs_shift_cv", "input_pct_above_10"]
    frames = []
    for k in SHOWCASE_K:
        a = attrs.merge(window_attributes(k), on="user_id")
        for t in TARGETS:
            for method in (E.BASELINE, E.PRIMARY):
                g = pe[(pe["target"] == t) & (pe["model"] == method[0]) & (pe["feature_set"] == method[1])
                       & (pe["k"] == k)]
                flagged = E.top_set(g.set_index("user_id")["abs_error"], HIGH_ERROR_FRAC)
                d = a.assign(high_error=a["user_id"].isin(flagged))
                res = E.compare_groups(d, "high_error", variables)
                frames.append(res.assign(target=t, model=method[0], feature_set=method[1], k=k))
    cols = ["target", "model", "feature_set", "k"]
    out = pd.concat(frames, ignore_index=True)
    return out[cols + [c for c in out.columns if c not in cols]]


def trimmed_metrics(reg: pd.DataFrame, pe: pd.DataFrame) -> pd.DataFrame:
    """
    Recompute MAE, RMSE and CCC after removing the highest-error participants, chosen from the method's
    own errors or from those of the direct estimate (gap 0).
    """
    rows = []
    reg0 = reg[reg["gap"] == 0]
    errors = pe.set_index(["target", "k", "model", "feature_set", "user_id"])["abs_error"].sort_index()
    for (t, k, m, fs), g in reg0.groupby(["target", "k", "model", "feature_set"]):
        rules = {"own": errors.loc[(t, k, m, fs)]}
        if (m, fs) != E.BASELINE:
            rules["direct"] = errors.loc[(t, k, *E.BASELINE)]
        for frac in TRIM_FRACS:
            for rule, errs in (rules.items() if frac > 0 else [("none", None)]):
                keep = g[~g["user_id"].isin(E.top_set(errs, frac))] if frac > 0 else g
                met = E.regression_metrics(keep["y_true"], keep["y_pred"])
                rows.append({"target": t, "k": k, "model": m, "feature_set": fs, "removed_frac": frac,
                             "removal_rule": rule, "mae": met["mae"], "rmse": met["rmse"], "ccc": met["ccc"]})
    return pd.DataFrame(rows)


def error_concentration(reg: pd.DataFrame, rep: Report):
    """
    Deliverable 4: measure how concentrated the errors are, describe on whom they fall and how much they
    affect the metrics. Save the related tables and figures and return the main tables.
    """
    pe = E.participant_errors(reg[reg["gap"] == 0], ["target", "model", "feature_set", "k"])
    conc = concentration_table(pe)
    rep.table(conc, "error_concentration", "Share of total |error| and squared error from the top 5%/10% "
              "participants, and Gini coefficient, per target x method x k (gap 0).")
    overlap = overlap_table(pe)
    rep.table(overlap, "error_overlap_vs_direct", "Overlap of the top-10% error participants between each model "
              "and the direct estimate (Jaccard) and Spearman correlation of per-participant |error|.")
    persist = persistence_table(pe)
    rep.table(persist, "error_persistence_vs_k7", "Overlap of top-10% error participants at each k with those at "
              "k = 7 (same method).")
    fig_lorenz(pe, rep)
    for k in SHOWCASE_K:
        fig_error_overlap(pe, k, rep)
    chars = characterise_high_error(pe, participant_attributes())
    rep.table(chars, "high_error_characteristics", "Top-10% error participants vs the rest: medians / proportions, "
              "Mann-Whitney or Fisher p, BH q-values, Cliff's delta or odds ratio.")
    trimmed = trimmed_metrics(reg, pe)
    rep.table(trimmed, "metrics_trimmed", "MAE/RMSE/CCC after removing the top 1-10% error participants (own "
              "worst participants, or those of the direct estimate).")
    return pe, conc, overlap, chars, trimmed


# ---------------------------------------------------------------------------
# 5. Split consistency
# ---------------------------------------------------------------------------

def kendalls_w(ranks: np.ndarray) -> float:
    """
    Compute Kendall's coefficient of concordance W from a (raters x items) rank matrix.
    """
    m, n = ranks.shape
    s = ((ranks.sum(0) - m * (n + 1) / 2) ** 2).sum()
    return float(12 * s / (m ** 2 * (n ** 3 - n)))


def split_consistency(reg: pd.DataFrame, methods, rep: Report):
    """
    Deliverable 5: assess how stable the results are across the 25 outer test folds (MAE spread and win
    rate against the direct estimate) and across repeats (method ranks and Kendall's W), at gap 0.
    """
    reg0 = reg[reg["gap"] == 0]
    fold = E.grouped_regression_metrics(reg0, BY + ["repeat", "fold"])
    base = fold[(fold["model"] == E.BASELINE[0]) & (fold["feature_set"] == E.BASELINE[1])]
    fold = fold.merge(base[["target", "k", "repeat", "fold", "mae"]].rename(columns={"mae": "mae_direct"}),
                      on=["target", "k", "repeat", "fold"])
    fold["mae_minus_direct"] = fold["mae"] - fold["mae_direct"]
    g = fold.groupby(BY)
    per_method = pd.DataFrame({"mae_fold_mean": g["mae"].mean(), "mae_fold_sd": g["mae"].std(),
                               "mae_fold_min": g["mae"].min(), "mae_fold_max": g["mae"].max(),
                               "win_rate_vs_direct": g["mae_minus_direct"].apply(lambda x: (x < 0).mean()),
                               "n_folds": g.size()}).reset_index()
    rep.table(per_method, "fold_consistency", "Across the 25 outer test folds: mean/SD/range of MAE and fraction "
              "of folds where the method beats the direct estimate (gap 0).")

    per_repeat = E.grouped_regression_metrics(reg0[reg0["model"] != "population_mean"], BY + ["repeat"])
    per_repeat["rank"] = per_repeat.groupby(["target", "k", "repeat"])["mae"].rank()
    ranks = per_repeat.groupby(BY)["rank"].agg(mean_rank="mean", sd_rank="std",
                                               share_first=lambda r: (r == 1).mean()).reset_index()
    w = (per_repeat.groupby(["target", "k"])
         .apply(lambda d: kendalls_w(d.pivot(index="repeat", columns=["model", "feature_set"], values="rank")
                                     .to_numpy()))
         .rename("kendalls_w").reset_index())
    ranks = ranks.merge(w, on=["target", "k"])
    rep.table(ranks, "rank_stability", "Rank of each method by MAE within each of the 5 repeats: mean/SD rank, "
              "share of repeats ranked first, Kendall's W (concordance across repeats).")
    fig_fold_distribution(fold, headline(methods, E.HEADLINE), rep)
    return fold, per_method, ranks


def fig_fold_distribution(fold: pd.DataFrame, methods, rep: Report):
    """
    Draw box and strip plots of the per-fold MAE (top) and of its difference with the direct estimate
    (bottom), by method and k.
    """
    learned = [m for m in methods if m not in (E.BASELINE, ("population_mean", "none"))]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH, 3.8), sharex=True)
    rng = np.random.default_rng(C.RANDOM_SEED)
    for j, t in enumerate(TARGETS):
        for i, (col, shown) in enumerate((("mae", methods), ("mae_minus_direct", learned))):
            ax = axes[i, j]
            for m, fs in shown:
                mi = methods.index((m, fs))  # same slot in both rows
                st = E.method_style(m, fs)
                for k in C.INPUT_LENGTHS:
                    v = fold[(fold["target"] == t) & (fold["model"] == m) & (fold["feature_set"] == fs)
                             & (fold["k"] == k)][col].to_numpy()
                    if v.size == 0:
                        continue
                    x = C.INPUT_LENGTHS.index(k) + dodge(mi, len(methods), 0.8)
                    ax.boxplot(v, positions=[x], widths=0.6 / len(methods), showfliers=False,
                               medianprops={"color": st["color"]}, whiskerprops={"linewidth": 0.5},
                               boxprops={"linewidth": 0.5}, capprops={"linewidth": 0.5})
                    ax.scatter(x + rng.uniform(-0.25, 0.25, v.size) / len(methods), v, s=3, color=st["color"],
                               marker=st["marker"] or "o", linewidths=0, alpha=0.7,
                               label=st["label"] if k == C.INPUT_LENGTHS[0] else None)
            if col == "mae_minus_direct":
                ax.axhline(0, color="black", linewidth=0.6)
                ax.set_ylabel(f"Fold MAE - direct ({E.TARGET_UNITS[t]})")
            else:
                ax.set_ylabel(f"Fold MAE ({E.TARGET_UNITS[t]})")
            panel_title(ax, f"{'abcd'[2 * i + j]}) {E.TARGET_LABELS[t]}")
    for ax in axes[-1]:
        ax.set_xticks(range(len(C.INPUT_LENGTHS)), [str(k) for k in C.INPUT_LENGTHS])
        ax.set_xlabel("Input length k (days)")
    legend_below(fig, axes[0], ncol=4, markerscale=3)
    fig.tight_layout()
    rep.figure(fig, "eval_fold_consistency", "Per-fold MAE (25 outer folds) by method and k (top) and per-fold "
               "MAE difference vs direct (bottom; below 0 = model better).")


# ---------------------------------------------------------------------------
# 6. Minimum number of days
# ---------------------------------------------------------------------------

def minimum_days(point: pd.DataFrame, boot_df: pd.DataFrame, summary: pd.DataFrame, rep: Report):
    """
    Deliverable 6: find the smallest k meeting a relative criterion (MAE within 10% of the 7-day MAE) or
    an absolute accuracy threshold, at gap 0, with bootstrap intervals on that k. Save the CSV and LaTeX
    tables.
    """
    p0, b0 = point[point["gap"] == 0], boot_df[boot_df["gap"] == 0]
    diff = E.paired_difference(b0, p0, BY, "k", {"k": 7})
    s = summary[summary["gap"] == 0].merge(diff, on=BY)
    ref7 = s[s["k"] == 7].set_index(["target", "model", "feature_set"])["mae"]
    # Replicate-wise minimum k: distribution of the answer itself under participant resampling.
    b = b0.merge(b0[b0["k"] == 7][["target", "model", "feature_set", "boot", "mae"]]
                 .rename(columns={"mae": "mae7"}), on=["target", "model", "feature_set", "boot"])
    b["ok_rel"] = b["mae"] - b["mae7"] <= REL_TOL * b["mae7"]
    b["ok_abs"] = b["mae"] <= b["target"].map(ABS_THRESHOLDS)
    k_boot = (b.groupby(["target", "model", "feature_set", "boot"])
              .apply(lambda d: pd.Series({"k_rel": E.smallest_k(d["k"], d["ok_rel"]),
                                          "k_abs": E.smallest_k(d["k"], d["ok_abs"], sustained=False)}))
              .reset_index())
    rows = []
    for (t, m, fs), d in s.groupby(["target", "model", "feature_set"]):
        if m == "population_mean":
            continue
        tol = REL_TOL * ref7[(t, m, fs)]
        thr = ABS_THRESHOLDS[t]
        kb = k_boot[(k_boot["target"] == t) & (k_boot["model"] == m) & (k_boot["feature_set"] == fs)]
        row = {"target": t, "model": m, "feature_set": fs, "mae_k7": ref7[(t, m, fs)], "rel_tol": tol,
               "abs_threshold": thr,
               "k_rel_point": E.smallest_k(d["k"], d["diff"] <= tol),
               "k_rel_ci": E.smallest_k(d["k"], d["diff_hi"] <= tol),
               "k_abs_point": E.smallest_k(d["k"], d["mae"] <= thr, sustained=False),
               "k_abs_ci": E.smallest_k(d["k"], d["mae_hi"] <= thr, sustained=False)}
        for crit in ("rel", "abs"):
            vals = kb[f"k_{crit}"].fillna(np.inf)  # inf: not reached within the longest window
            row[f"k_{crit}_boot_lo"], row[f"k_{crit}_boot_hi"] = vals.quantile([0.025, 0.975], interpolation="lower")
            row[f"k_{crit}_boot_share_never"] = np.isinf(vals).mean()
        for k in C.INPUT_LENGTHS:
            r = d[d["k"] == k].iloc[0]
            row[f"mae_k{k}"], row[f"mae_k{k}_lo"], row[f"mae_k{k}_hi"] = r["mae"], r["mae_lo"], r["mae_hi"]
        rows.append(row)
    rows.sort(key=lambda r: (TARGETS.index(r["target"]), E.method_sort_key(r["model"], r["feature_set"])))
    table = pd.DataFrame(rows)
    n_boot = b0["boot"].nunique()
    rep.table(table, "minimum_days", f"Smallest k (gap 0) whose MAE is within {REL_TOL:.0%} of the 7-day MAE "
              f"(point / upper-CI criterion) or below an absolute threshold ({ABS_THRESHOLDS['ref_mean']} mmol/L, "
              f"{ABS_THRESHOLDS['ref_cv']} CV points), with bootstrap intervals of the minimum k.")
    rep.latex(_minimum_days_latex(table), "table_minimum_days",
              f"Minimum number of input days (gap 0). Relative: smallest $k$ with MAE within {100 * REL_TOL:.0f}\\% "
              "of the 7-day MAE for that $k$ and all longer windows (point estimate; in brackets the 95\\% interval "
              f"of this $k$ over {n_boot} participant-bootstrap replicates). Absolute: smallest $k$ with "
              f"MAE $\\le$ {ABS_THRESHOLDS['ref_mean']} mmol/L (mean) or {ABS_THRESHOLDS['ref_cv']} CV points. "
              "$>$7: not reached within 7 days.",
              "tab:min_days", "LaTeX minimum-days table (relative and absolute criteria with bootstrap intervals).",
              "llcccc")
    return table


def _fmt_k(k, lo=None, hi=None) -> str:
    """
    Format a minimum number of days, optionally with its interval (for example '3 [2, 5]'). '>7' means
    the criterion is not met within the longest window.
    """
    def one(v):
        return f">{max(C.INPUT_LENGTHS)}" if not np.isfinite(v) else str(int(v))
    return one(k) if lo is None else f"{one(k)} [{one(lo)}, {one(hi)}]"


def _minimum_days_latex(table: pd.DataFrame) -> pd.DataFrame:
    """
    Format the rows of the minimum-days table for the main methods, ready for the paper.
    """
    rows = []
    for r in table[[m in E.HEADLINE for m in zip(table["model"], table["feature_set"])]].itertuples():
        digits = 2 if r.target == "ref_mean" else 1
        rows.append({"Target": E.TARGET_LABELS[r.target], "Method": E.method_label(r.model, r.feature_set),
                     "MAE k=1": E.format_ci(r.mae_k1, r.mae_k1_lo, r.mae_k1_hi, digits),
                     "MAE k=7": E.format_ci(r.mae_k7, r.mae_k7_lo, r.mae_k7_hi, digits),
                     "k (relative)": _fmt_k(r.k_rel_point, r.k_rel_boot_lo, r.k_rel_boot_hi),
                     "k (absolute)": _fmt_k(r.k_abs_point, r.k_abs_boot_lo, r.k_abs_boot_hi)})
    df = pd.DataFrame(rows)
    df.loc[df["Target"].duplicated(), "Target"] = ""
    return df


# ---------------------------------------------------------------------------
# 7. Classification of high reference CV
# ---------------------------------------------------------------------------

def classification(clf: pd.DataFrame, boot: E.Bootstrap, rep: Report):
    """
    Deliverable 7: evaluate the high-CV classifiers. Save the metrics table with bootstrap CIs, the plot
    of ROC-AUC, PR-AUC and Brier score against k, and the ROC, precision-recall and calibration figures.
    """
    by = ["model", "feature_set", "k", "gap"]
    table = E.classification_table(clf, by, boot)
    rep.table(table, "classification_metrics", "High-CV classification (ref CV > training 75th percentile): "
              "ROC-AUC, PR-AUC, sensitivity/specificity of the provided decisions (y_pred, training-chosen "
              "threshold), Brier, with 95% participant-bootstrap CIs; every model and window.")
    methods = headline(E.sorted_methods(clf), E.HEADLINE_CLF)
    t0 = table[table["gap"] == 0]
    fig, axes = plt.subplots(3, 1, figsize=(COL_WIDTH, 5.0), sharex=True)
    for ax, (metric, label) in zip(axes, (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("brier", "Brier score"))):
        plot_ci_lines(ax, t0.dropna(subset=[metric]), "k", metric, methods)
        ax.set_ylabel(label)
        panel_title(ax, f"{'abc'[['roc_auc', 'pr_auc', 'brier'].index(metric)]}) {label}")
    axes[1].axhline(t0["prevalence"].mean(), color="#7F7F7F", linestyle=":", linewidth=1, label="Prevalence (chance)")
    prior = t0[t0["model"] == "population_prevalence"]
    if not prior.empty:  # no-information reference for the Brier score
        axes[2].axhline(prior["brier"].mean(), color="#7F7F7F", linestyle="--", linewidth=1,
                        label=E.method_label("population_prevalence", "none"))
    axes[-1].set_xlabel("Input length k (days)")
    axes[-1].set_xticks(C.INPUT_LENGTHS)
    legend_below(fig, axes)
    fig.tight_layout()
    rep.figure(fig, "eval_classification_vs_days", "High-CV classification: ROC-AUC, PR-AUC and Brier (95% CI) vs "
               "k at gap 0; Brier only for calibrated probabilities.")
    fig_roc_pr(clf, methods, rep)
    fig_calibration(clf, methods, rep)
    return table


def fig_roc_pr(clf: pd.DataFrame, methods, rep: Report):
    """
    Plot the pooled ROC and precision-recall curves at k = 1 (dotted) and k = 7 (solid), at gap 0.
    """
    fig, axes = plt.subplots(1, 2, figsize=(COL_WIDTH, 2.0))
    for m, fs in methods:
        st = E.method_style(m, fs)
        for k, ls in zip(SHOWCASE_K, (":", "-")):
            d = clf[(clf["model"] == m) & (clf["feature_set"] == fs) & (clf["k"] == k) & (clf["gap"] == 0)]
            if d.empty:
                continue
            fpr, tpr, _ = roc_curve(d["y_true"], d["y_prob"])
            prec, rec, _ = precision_recall_curve(d["y_true"], d["y_prob"])
            axes[0].plot(fpr, tpr, color=st["color"], linestyle=ls, linewidth=1,
                         label=st["label"] if k == SHOWCASE_K[-1] else None)
            axes[1].plot(rec, prec, color=st["color"], linestyle=ls, linewidth=1)
    for k, ls in zip(SHOWCASE_K, (":", "-")):  # line-style key for k
        axes[0].plot([], [], color="#555555", linestyle=ls, linewidth=1, label=f"k = {k}")
    axes[0].plot([0, 1], [0, 1], color="#AAAAAA", linewidth=0.6)
    axes[1].axhline(clf["y_true"].mean(), color="#AAAAAA", linewidth=0.6)
    axes[0].set(xlabel="1 - specificity", ylabel="Sensitivity")
    axes[1].set(xlabel="Recall (sensitivity)", ylabel="Precision")
    panel_title(axes[0], "a) ROC")
    panel_title(axes[1], "b) Precision-recall")
    legend_below(fig, axes)
    fig.tight_layout()
    rep.figure(fig, "eval_roc_pr", "ROC and precision-recall curves for high reference CV, k = 1 (dotted) and "
               "k = 7 (solid), pooled over repeats.")


def fig_calibration(clf: pd.DataFrame, methods, rep: Report):
    """
    Plot reliability diagrams at k = 1 and 7 (gap 0) for the classifiers that output probabilities.
    """
    prob_methods = [m for m in methods
                    if clf.loc[(clf["model"] == m[0]) & (clf["feature_set"] == m[1]), "is_probability"].all()]
    fig, axes = plt.subplots(1, 2, figsize=(COL_WIDTH, 1.9), sharey=True)
    for ax, k in zip(axes, SHOWCASE_K):
        for m, fs in prob_methods:
            d = clf[(clf["model"] == m) & (clf["feature_set"] == fs) & (clf["k"] == k) & (clf["gap"] == 0)]
            cal = E.reliability_curve(d["y_true"], d["y_prob"])
            st = E.method_style(m, fs)
            ax.plot(cal["mean_predicted"], cal["observed"], color=st["color"], marker=st["marker"] or None,
                    linestyle=st["linestyle"], markersize=2.5, label=st["label"])
        ax.plot([0, 1], [0, 1], color="#AAAAAA", linewidth=0.6)
        ax.set_xlabel("Predicted probability")
        panel_title(ax, f"{'ab'[SHOWCASE_K.index(k)]}) k = {k}")
    axes[0].set_ylabel("Observed frequency")
    legend_below(fig, axes)
    fig.tight_layout()
    rep.figure(fig, "eval_calibration", "Calibration (reliability) of predicted high-CV probabilities, decile "
               "bins, k = 1 and 7.")


# ---------------------------------------------------------------------------
# Key findings and summary
# ---------------------------------------------------------------------------

def _row(df: pd.DataFrame, **kw) -> pd.Series:
    """
    Return the first row of a DataFrame matching all the given column values.
    """
    mask = np.logical_and.reduce([df[c] == v for c, v in kw.items()])
    return df[mask].iloc[0]


VARIABLE_LABELS = {
    "ref_mean": "reference mean glucose (mmol/L)", "ref_cv": "reference CV (%)",
    "ref_pct_above_7_8": "reference time > 7.8 mmol/L (%)", "ref_pct_above_10": "reference time > 10 mmol/L (%)",
    "ref_max": "reference max glucose (mmol/L)", "bmi": "BMI (kg/m2)", "age": "age (years)", "is_female": "female",
    "any_diagnosis": "any diagnosed disease", "glucose_related_diagnosis": "diabetes/metabolic diagnosis",
    "ref_coverage": "reference coverage", "input_coverage": "input coverage",
    "abs_shift_mean": "|input - reference| mean glucose (mmol/L)", "abs_shift_cv": "|input - reference| CV (points)",
    "input_pct_above_10": "input time > 10 mmol/L (%)",
}


def _describe_groups(r) -> str:
    """
    Describe the difference between high-error participants and the rest for one variable, using
    proportions for binary variables and medians and means otherwise.
    """
    if r.kind == "binary":
        return f"{r.flagged:.0%} vs {r.rest:.0%} (OR {r.effect:.2f}, q={r.q_value:.2g})"
    return (f"median {r.flagged:.3g} vs {r.rest:.3g} (mean {r.flagged_mean:.3g} vs {r.rest_mean:.3g}; "
            f"Cliff's delta {r.effect:+.2f}, q={r.q_value:.2g})")


def _fmt_p(p: float, n_boot: int) -> str:
    """
    Format a bootstrap p-value, reporting zero as below the bootstrap resolution 2 / n_boot.
    """
    return f"p<{2 / n_boot:.2g}" if p == 0 else f"p={p:.3f}"


def key_findings(summary, conc, overlap, chars, trimmed, fold_tab, ranks, min_days, clf_table,
                 n_boot: int) -> list[str]:
    """
    Turn the result tables into templated sentences with exact numbers, mainly comparing the direct
    estimate with the primary model.
    """
    out = []
    pm, pf = E.PRIMARY
    bm, bf = E.BASELINE
    for t in TARGETS:
        u, lab = E.TARGET_UNITS[t], E.TARGET_LABELS[t]
        d = {k: _row(summary, target=t, model=bm, feature_set=bf, k=k, gap=0) for k in (1, 7)}
        p = {k: _row(summary, target=t, model=pm, feature_set=pf, k=k, gap=0) for k in (1, 7)}
        pop = _row(summary, target=t, model="population_mean", feature_set="none", k=7, gap=0)
        out.append(
            f"**{lab}: error vs days.** Direct MAE {E.format_ci(d[1].mae, d[1].mae_lo, d[1].mae_hi)} {u} "
            f"(k=1) vs {E.format_ci(d[7].mae, d[7].mae_lo, d[7].mae_hi)} (k=7), with bias {d[1].bias:+.2f} / "
            f"{d[7].bias:+.2f}; {E.method_label(pm, pf)}: "
            f"{E.format_ci(p[1].mae, p[1].mae_lo, p[1].mae_hi)} -> {E.format_ci(p[7].mae, p[7].mae_lo, p[7].mae_hi)}. "
            f"Paired MAE difference (model - direct): k=1 {p[1].mae_diff:+.3f} [{p[1].mae_diff_lo:+.3f}, "
            f"{p[1].mae_diff_hi:+.3f}] ({_fmt_p(p[1].mae_p_value, n_boot)}); k=7 {p[7].mae_diff:+.3f} "
            f"[{p[7].mae_diff_lo:+.3f}, {p[7].mae_diff_hi:+.3f}] ({_fmt_p(p[7].mae_p_value, n_boot)}). Population-mean "
            f"baseline MAE {pop.mae:.2f}. CCC at k=7: direct {d[7].ccc:.2f}, model {p[7].ccc:.2f}. Versus the "
            f"calibrated direct estimate (input mean/CV linearly recalibrated on training data) the MAE difference model - calibrated is "
            f"{p[1].mae_diff_vs_cal:+.3f} [{p[1].mae_diff_lo_vs_cal:+.3f}, {p[1].mae_diff_hi_vs_cal:+.3f}] (k=1) and "
            f"{p[7].mae_diff_vs_cal:+.3f} [{p[7].mae_diff_lo_vs_cal:+.3f}, {p[7].mae_diff_hi_vs_cal:+.3f}] (k=7).")
        c = {m: _row(conc, target=t, model=m[0], feature_set=m[1], k=7) for m in (E.BASELINE, E.PRIMARY)}
        c1 = {m: _row(conc, target=t, model=m[0], feature_set=m[1], k=1) for m in (E.BASELINE, E.PRIMARY)}
        ov = {k: _row(overlap, target=t, k=k, model=pm, feature_set=pf) for k in (1, 7)}
        trim = _row(trimmed, target=t, k=7, model=pm, feature_set=pf, removed_frac=0.05, removal_rule="own")
        full = _row(trimmed, target=t, k=7, model=pm, feature_set=pf, removed_frac=0.0)
        out.append(
            f"**{lab}: error concentration.** At k=7 the top 10% of participants carry "
            f"{c[E.BASELINE].abs_top10:.0%} (direct) / {c[E.PRIMARY].abs_top10:.0%} (model) of total |error| and "
            f"{c[E.BASELINE].sq_top10:.0%} / {c[E.PRIMARY].sq_top10:.0%} of squared error (k=1: "
            f"{c1[E.BASELINE].abs_top10:.0%} / {c1[E.PRIMARY].abs_top10:.0%} of |error|). Same participants? "
            f"top-10% Jaccard direct vs model = {ov[1].jaccard_top10:.2f} (k=1), {ov[7].jaccard_top10:.2f} (k=7); "
            f"Spearman of per-participant |error| = {ov[1].spearman_abs_error:.2f} / {ov[7].spearman_abs_error:.2f}. "
            f"Removing the model's own worst 5% lowers its k=7 MAE from {full.mae:.3f} to {trim.mae:.3f} {u} "
            f"and RMSE from {full.rmse:.3f} to {trim.rmse:.3f}.")
        ch = chars[(chars["target"] == t) & (chars["model"] == pm) & (chars["feature_set"] == pf)
                   & (chars["k"] == 7) & (chars["q_value"] < 0.05)].sort_values("p_value")
        if len(ch):
            desc = "; ".join(f"{VARIABLE_LABELS.get(r.variable, r.variable)} {_describe_groups(r)}"
                             for r in ch.head(6).itertuples())
            out.append(f"**{lab}: who are the high-error participants?** ({E.method_label(pm, pf)}, k=7, top "
                       f"{HIGH_ERROR_FRAC:.0%} vs rest, BH q < 0.05, strongest first): {desc}.")
        fw = {k: _row(fold_tab, target=t, model=pm, feature_set=pf, k=k, gap=0) for k in (1, 7)}
        rk = {k: _row(ranks, target=t, model=pm, feature_set=pf, k=k, gap=0) for k in (1, 7)}
        n_ranked = len(ranks[(ranks["target"] == t) & (ranks["k"] == 7)])
        out.append(
            f"**{lab}: split consistency.** {E.method_label(pm, pf)} beats direct in {fw[1].win_rate_vs_direct:.0%} "
            f"(k=1) and {fw[7].win_rate_vs_direct:.0%} (k=7) of the {fw[7].n_folds} outer test folds; fold MAE SD "
            f"{fw[1].mae_fold_sd:.3f} / {fw[7].mae_fold_sd:.3f} {u}. Mean rank among {n_ranked} learned+direct "
            f"methods over repeats: {rk[1].mean_rank:.1f} (k=1), {rk[7].mean_rank:.1f} (k=7); Kendall's W "
            f"{rk[1].kendalls_w:.2f} / {rk[7].kendalls_w:.2f}.")
        md = min_days[min_days["target"] == t]
        parts = [f"{E.method_label(r.model, r.feature_set)}: relative {_fmt_k(r.k_rel_point, r.k_rel_boot_lo, r.k_rel_boot_hi)}"
                 f", absolute {_fmt_k(r.k_abs_point, r.k_abs_boot_lo, r.k_abs_boot_hi)}"
                 for r in md.itertuples() if (r.model, r.feature_set) in (E.BASELINE, ("calibrated_direct", "single"), E.PRIMARY, E.SELECTED)]
        out.append(f"**{lab}: minimum days** (within {REL_TOL:.0%} of 7-day MAE / MAE <= {ABS_THRESHOLDS[t]} {u}; "
                   f"[95% bootstrap interval]): " + "; ".join(parts) + ".")
    if clf_table is not None:
        parts = []
        shown = (E.BASELINE_CLF, ("calibrated_direct", "single"), E.PRIMARY_CLF, E.SELECTED)
        for m in [m for m in E.sorted_methods(clf_table) if m in shown]:
            r1 = _row(clf_table, model=m[0], feature_set=m[1], k=1, gap=0)
            r7 = _row(clf_table, model=m[0], feature_set=m[1], k=7, gap=0)
            parts.append(f"{E.method_label(*m)} ROC-AUC {E.format_ci(r1.roc_auc, r1.roc_auc_lo, r1.roc_auc_hi)} (k=1) "
                         f"-> {E.format_ci(r7.roc_auc, r7.roc_auc_lo, r7.roc_auc_hi)} (k=7), sensitivity at the training-chosen threshold "
                         f"{r1.sensitivity:.2f} -> {r7.sensitivity:.2f}"
                         + (f", Brier {r1.brier:.3f} -> {r7.brier:.3f}" if np.isfinite(r7.brier) else ""))
        out.append(f"**High-CV classification** (prevalence {clf_table['prevalence'].mean():.0%}): " + "; ".join(parts) + ".")
    return out


def summary_markdown(rep: Report, completeness_lines: list[str], n_boot: int) -> str:
    """
    Assemble the markdown summary: how to read the results, key findings, index of figures and tables,
    input completeness and notes.
    """
    lines = ["# Evaluation summary (generated by scripts/05_evaluate.py)", "",
             "## How to read these results", "",
             f"- Errors are prediction - observed; MAE/RMSE/bias pooled over all 5 repeats x 5 outer folds "
             f"(each participant counted once per repeat). 95% CIs: percentile bootstrap resampling whole "
             f"participants ({n_boot} replicates, seed {C.RANDOM_SEED}); the same replicates are used for every "
             f"method/window, so differences (model - direct, k - 7) are paired.",
             f"- No model selection on test folds: the primary learned model is declared a priori as "
             f"**{E.method_label(*E.PRIMARY)}**; the reference baseline is the **direct** estimate (input-window mean "
             f"/ CV). Other models are secondary comparisons. 'Inner-CV selected' picks, in each outer split, the "
             f"method with the best inner-CV score (outer-training data only; the tuned models' scores are grid "
             f"maxima, so slightly optimistic in the selection).",
             "- Classification decisions (sensitivity/specificity) use the provided y_pred = y_prob >= threshold, "
             "with the threshold chosen on outer-training data by Youden's J; the class cutoff is the training "
             "75th percentile of reference CV.",
             "- CIs reflect participant sampling only, not variability of the fitted model across training sets "
             "(split variability is shown separately in the fold-consistency outputs).",
             f"- High-error participants: top {HIGH_ERROR_FRAC:.0%} by repeat-averaged |error|. Tests: Mann-Whitney "
             "(Cliff's delta) / Fisher (odds ratio), Benjamini-Hochberg q within each comparison; exploratory.",
             f"- Absolute thresholds for the minimum-days table ({ABS_THRESHOLDS['ref_mean']} mmol/L, "
             f"{ABS_THRESHOLDS['ref_cv']} CV points) are proposals: 0.2 mmol/L of mean glucose is ~0.09 points of "
             "GMI (below HbA1c assay precision); 2 CV points is about half the between-participant SD of the "
             "reference CV. The relative criterion (within 10% of the 7-day MAE) depends on k=7 being the longest "
             "window available, not a true plateau.", "",
             "## Key findings", ""]
    lines += [f"{i}. {f}" for i, f in enumerate(rep.findings, 1)]
    lines += ["", "## Figures and tables", ""]
    lines += [f"- `{p.relative_to(C.ROOT) if p.is_relative_to(C.ROOT) else p}` - {t}" for p, t in rep.artefacts]
    lines += ["", "## Input completeness", ""] + [f"- {l}" for l in completeness_lines]
    if rep.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in rep.notes]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------

def parse_args():
    """
    Define and read the command-line options of the script.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred-dir", type=Path, default=C.PREDICTIONS_DIR)
    ap.add_argument("--fig-dir", type=Path, default=C.FIGURES_DIR)
    ap.add_argument("--out-dir", type=Path, default=C.RESULTS_DIR / "evaluation")
    ap.add_argument("--hparams", type=Path, default=C.RESULTS_DIR / "models" / "hparams.csv",
                    help="inner-CV scores per outer split (for the inner-CV selected method)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--summary", type=Path, default=None, help="also write the markdown summary to this file")
    return ap.parse_args()


def main():
    """
    Run the whole evaluation: load the predictions, add the inner-CV selected method, produce all
    figures and tables, then print the summary and optionally save it to a file.
    """
    args = parse_args()
    apply_paper_style()
    rep = Report(args.fig_dir, args.out_dir)
    reg, clf = load_predictions(args.pred_dir)
    comp = completeness(reg)
    print("\n".join(comp))
    if args.hparams.exists():
        reg, clf = add_inner_cv_selection(reg, clf, pd.read_csv(args.hparams), rep)
    else:
        rep.notes.append(f"{args.hparams} not found: no inner-CV selected method.")
    boot = E.Bootstrap.make(load_targets()["user_id"], n_boot=args.n_boot)
    methods = E.sorted_methods(reg)

    point, boot_df, summary = regression_summary(reg, boot, rep)
    fig_error_vs_days(summary, methods, rep)
    fig_gap_curves(summary, rep)
    for t in TARGETS:
        fig_agreement(reg, t, rep)
    main_table(summary, methods, rep)
    print("regression metrics done")

    pe, conc, overlap, chars, trimmed = error_concentration(reg, rep)
    print("error concentration done")
    fold, fold_tab, ranks = split_consistency(reg, methods, rep)
    min_days = minimum_days(point, boot_df, summary, rep)
    print("split consistency and minimum days done")
    clf_table = classification(clf, boot, rep) if clf is not None else None
    if clf is None:
        rep.notes.append("classification.parquet not found: classification outputs skipped.")
    rep.findings = key_findings(summary, conc, overlap, chars, trimmed, fold_tab, ranks, min_days, clf_table,
                                args.n_boot)
    text = summary_markdown(rep, comp, args.n_boot)
    print(text)
    if args.summary:
        args.summary.write_text(text)


if __name__ == "__main__":
    main()