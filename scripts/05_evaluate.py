"""Evaluation of the out-of-fold predictions: error vs days and error analysis.

Reads results/predictions/ and results/models/hparams.csv; writes
results/evaluation/*.{csv,tex} and figures/eval_*.png, and prints a summary.
No model is selected on test folds: the primary model (ridge on CGM features) is
fixed in advance, and the "inner-CV selected" method only uses inner-CV scores.

Usage: PYTHONPATH=. python scripts/05_evaluate.py
"""

import ast
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cgm_days import config as C
from src.cgm_days import evaluation as E
from src.cgm_days.data import load_cgm, load_participants
from src.cgm_days.features import load_features, load_targets
from src.cgm_days.stats import COL_WIDTH, apply_paper_style, k_colors

BY = ["target", "model", "feature_set", "k", "gap"]
TARGETS = ["ref_mean", "ref_cv"]
N_BOOT = 1000                       # participant-bootstrap replicates for the CIs
SHOWCASE_K = (1, 7)                 # input lengths shown in per-participant figures
TOP_FRACS = (0.05, 0.10)            # "top x% participants" for error concentration
HIGH_ERROR_FRAC = 0.10              # definition of high-error participants
TRIM_FRACS = (0.0, 0.01, 0.02, 0.05, 0.10)
DISEASES_GLUCOSE = {"type_two_diabetes", "gestational_diabetes", "metabolic_disease"}


@dataclass
class Report:
    """Collects the saved figures and tables (path and one-line takeaway) and the key findings for the summary."""
    fig_dir: Path
    out_dir: Path
    artefacts: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def figure(self, fig, name: str, takeaway: str):
        """Save a figure in fig_dir (png) and record it with its takeaway."""
        paths = E.save_figure(fig, name, self.fig_dir)
        self.artefacts.append((paths[0], takeaway))

    def table(self, df: pd.DataFrame, name: str, takeaway: str, float_format: str = "%.4g"):
        """Save a table as CSV in out_dir and record it with its takeaway."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{name}.csv"
        df.to_csv(path, index=False, float_format=float_format)
        self.artefacts.append((path, takeaway))

    def latex(self, df: pd.DataFrame, name: str, caption: str, label: str, takeaway: str, col_format=None):
        """Save a table as a LaTeX file in out_dir (the folder must already exist) and record it."""
        path = self.out_dir / f"{name}.tex"
        path.write_text(E.to_latex_table(df, caption, label, col_format))
        self.artefacts.append((path, takeaway))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_predictions(pred_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Read results/predictions/regression.parquet and, if present, classification.parquet (else None)."""
    reg = pd.read_parquet(pred_dir / "regression.parquet")
    clf_path = pred_dir / "classification.parquet"
    clf = pd.read_parquet(clf_path) if clf_path.exists() else None
    return reg, clf


def completeness(reg: pd.DataFrame) -> list[str]:
    """One line per target and method saying whether all windows and repeats are present in the predictions."""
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
    """Add the 'Inner-CV selected' method to the predictions and save how often each model was chosen.

    The choice in each outer split uses the inner-CV scores of hparams.csv only.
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
    """One row per participant with the variables used to describe high-error participants.

    Covariates, diagnosis flags, reference-period glucose statistics and coverage, and
    targets. Read from data/processed/ (local only, never saved as is).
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
    """Attributes of the input window (k, gap) per participant.

    Input coverage, absolute difference between input and reference (mean and CV) and
    input time above 10 mmol/L.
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
    """Horizontal offset of the i-th of n series, so that their error bars do not overlap."""
    return 0.0 if n == 1 else (i - (n - 1) / 2) * width / (n - 1)


def plot_ci_lines(ax, df: pd.DataFrame, x: str, y: str, methods, dodge_width: float = 0.35):
    """One line per method with 95% CI error bars (columns y, y_lo, y_hi); methods without data are skipped."""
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
    """Single legend without duplicate labels, centred below the figure."""
    handles, labels = {}, []
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in handles:
                handles[l] = h
                labels.append(l)
    fig.legend([handles[l] for l in labels], labels, loc="upper center", ncol=ncol,
               bbox_to_anchor=(0.5, 0.0), frameon=False, markerscale=markerscale)


def panel_title(ax, text: str):
    """Small left-aligned panel title."""
    ax.set_title(text, fontsize=7.5, loc="left")


def shared_labels(fig, xlabel: str, ylabel: str):
    """One x label and one y label for a grid of panels."""
    fig.supxlabel(xlabel, fontsize=7.5)
    fig.supylabel(ylabel, fontsize=7.5)


def per_participant(reg: pd.DataFrame, target: str, method, k: int, gap: int = 0) -> pd.DataFrame:
    """Observed and predicted values per participant for one method and window, averaged over repeats."""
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
    """All regression metrics with participant-bootstrap CIs, and paired differences with the baselines.

    Paired MAE and RMSE differences are computed against the direct and the calibrated
    direct estimates. Saves regression_metrics.csv.

    Returns:
        tuple: (point estimates, bootstrap replicates, summary table).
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
    """A metric with its 95% CI against the input length k (gap 0), one panel per target.

    The population mean does not depend on k and is drawn as a horizontal line.

    Returns:
        tuple: (figure, file name, takeaway) for Report.figure.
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
    """Keep only the methods shown in the main figures, in their original order."""
    return [m for m in methods if m in chosen]


def fig_error_vs_days(summary: pd.DataFrame, methods, rep: Report):
    """Main figure: MAE and bias of the main methods against the number of input days (gap 0)."""
    rep.figure(*fig_metric_vs_days(
        summary, headline(methods, E.HEADLINE), "mae", "eval_error_vs_days",
        "MAE vs number of input days (gap 0) with 95% CIs: baselines, primary and inner-CV selected model; the "
        "grey dotted line is the population-mean (no-CGM) baseline."))
    rep.figure(*fig_metric_vs_days(
        summary, headline(methods, E.HEADLINE), "bias", "eval_bias_vs_days",
        "Bias (prediction - observed) vs number of input days (gap 0): the direct estimate under-estimates mean "
        "glucose and over-estimates CV (slow upward glucose drift and study-day 1/2/5/6 morning spikes, see "
        "stats outputs); fitted methods remove the bias."))
    rep.figure(*fig_metric_vs_days(
        summary, headline(methods, E.HEADLINE), "mae", "eval_error_vs_days_readme",
        "Horizontal version for README.", horizontal=True))


def fig_gap_curves(summary: pd.DataFrame, rep: Report):
    """MAE against the gap before the reference period, one line per k.

    Shown for the direct estimate and the primary model.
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
    """Observed-vs-predicted plots for one target: direct vs primary model, k = 1 and 7."""
    methods = [E.BASELINE, E.PRIMARY]
    unit = E.TARGET_UNITS[target]
    fig, axes = plt.subplots(2, 2, figsize=(COL_WIDTH, 3.5), sharex=True, sharey=True)
    for i, k in enumerate(SHOWCASE_K):
        for j, method in enumerate(methods):
            ax, d = axes[i, j], per_participant(reg, target, method, k)
            st = E.method_style(*method)
            met = E.regression_metrics(d["y_true"], d["y_pred"])
            ax.scatter(d["y_true"], d["y_pred"], s=3, alpha=0.5, color=st["color"], linewidths=0)
            lims = np.percentile(np.r_[d["y_true"], d["y_pred"]], [0, 100])
            ax.plot(lims, lims, color="black", linewidth=0.7)
            text = f"MAE {met['mae']:.2f}\nCCC {met['ccc']:.2f}"
            ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", fontsize=6)
            panel_title(ax, f"{'abcd'[2 * i + j]}) {E.method_label(*method)}, k = {k}")
    shared_labels(fig, f"Observed reference {E.TARGET_NOUNS[target]} ({unit})", f"Predicted ({unit})")
    takeaway = "Observed vs predicted (repeat-averaged) with identity line, direct vs primary, k = 1 and 7."
    fig.tight_layout()
    rep.figure(fig, f"eval_scatter_{target}", f"{E.TARGET_LABELS[target]}: {takeaway}")


def main_table(summary: pd.DataFrame, methods, rep: Report):
    """Main LaTeX results table: MAE [95% CI] of each method at k = 1, 3 and 7 (gap 0), both targets."""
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
    """Share of total absolute and squared error carried by the top 5% and 10% of participants, and Gini."""
    rows = []
    for key, g in pe.groupby(["target", "model", "feature_set", "k"]):
        row = dict(zip(["target", "model", "feature_set", "k"], key))
        for frac in TOP_FRACS:
            row[f"abs_top{int(frac * 100)}"] = E.top_share(g["abs_error"], frac)
            row[f"sq_top{int(frac * 100)}"] = E.top_share(g["sq_error"], frac)
        row["gini_abs"] = E.gini(g["abs_error"])
        rows.append(row)
    return pd.DataFrame(rows)


def fig_lorenz(pe: pd.DataFrame, rep: Report):
    """Share of total absolute error against share of participants: direct vs primary model, k = 1 and 7."""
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
    """Per-participant absolute error of the direct estimate vs the primary model (log scales), top 10% highlighted."""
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
    """Compare the top-10% error participants with the rest on clinical and recording variables.

    Done for the direct estimate and the primary model at k = 1 and 7 (exploratory tests,
    see evaluation.compare_groups).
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
    """MAE, RMSE and CCC after removing the highest-error participants (gap 0).

    The removed participants are the method's own worst ones, or those of the direct estimate.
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
    """How concentrated are the errors, on whom do they fall and how much do they weigh on the metrics?

    Saves the concentration, high-error and trimmed tables and the related figures.

    Returns:
        tuple: (per-participant errors, concentration, characteristics, trimmed metrics).
    """
    pe = E.participant_errors(reg[reg["gap"] == 0], ["target", "model", "feature_set", "k"])
    conc = concentration_table(pe)
    rep.table(conc, "error_concentration", "Share of total |error| and squared error from the top 5%/10% "
              "participants, and Gini coefficient, per target x method x k (gap 0).")
    fig_lorenz(pe, rep)
    for k in SHOWCASE_K:
        fig_error_overlap(pe, k, rep)
    chars = characterise_high_error(pe, participant_attributes())
    rep.table(chars, "high_error_characteristics", "Top-10% error participants vs the rest: medians / proportions, "
              "Mann-Whitney or Fisher p, BH q-values, Cliff's delta or odds ratio.")
    trimmed = trimmed_metrics(reg, pe)
    rep.table(trimmed, "metrics_trimmed", "MAE/RMSE/CCC after removing the top 1-10% error participants (own "
              "worst participants, or those of the direct estimate).")
    return pe, conc, chars, trimmed


# ---------------------------------------------------------------------------
# Key findings and summary
# ---------------------------------------------------------------------------

def _row(df: pd.DataFrame, **kw) -> pd.Series:
    """First row of `df` matching all the given column values."""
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
    """Text comparing high-error participants with the rest for one variable (proportions or medians and means)."""
    if r.kind == "binary":
        return f"{r.flagged:.0%} vs {r.rest:.0%} (OR {r.effect:.2f}, q={r.q_value:.2g})"
    return (f"median {r.flagged:.3g} vs {r.rest:.3g} (mean {r.flagged_mean:.3g} vs {r.rest_mean:.3g}; "
            f"Cliff's delta {r.effect:+.2f}, q={r.q_value:.2g})")


def _fmt_p(p: float, n_boot: int) -> str:
    """Format a bootstrap p-value; 0 is reported as below the bootstrap resolution 2 / n_boot."""
    return f"p<{2 / n_boot:.2g}" if p == 0 else f"p={p:.3f}"


def key_findings(summary, conc, chars, trimmed, n_boot: int) -> list[str]:
    """Turn the result tables into short sentences with the exact numbers, mainly direct vs primary model."""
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
        trim = _row(trimmed, target=t, k=7, model=pm, feature_set=pf, removed_frac=0.05, removal_rule="own")
        full = _row(trimmed, target=t, k=7, model=pm, feature_set=pf, removed_frac=0.0)
        out.append(
            f"**{lab}: error concentration.** At k=7 the top 10% of participants carry "
            f"{c[E.BASELINE].abs_top10:.0%} (direct) / {c[E.PRIMARY].abs_top10:.0%} (model) of total |error| and "
            f"{c[E.BASELINE].sq_top10:.0%} / {c[E.PRIMARY].sq_top10:.0%} of squared error (k=1: "
            f"{c1[E.BASELINE].abs_top10:.0%} / {c1[E.PRIMARY].abs_top10:.0%} of |error|). "
            f"Removing the model's own worst 5% lowers its k=7 MAE from {full.mae:.3f} to {trim.mae:.3f} {u} "
            f"and RMSE from {full.rmse:.3f} to {trim.rmse:.3f}.")
        ch = chars[(chars["target"] == t) & (chars["model"] == pm) & (chars["feature_set"] == pf)
                   & (chars["k"] == 7) & (chars["q_value"] < 0.05)].sort_values("p_value")
        if len(ch):
            desc = "; ".join(f"{VARIABLE_LABELS.get(r.variable, r.variable)} {_describe_groups(r)}"
                             for r in ch.head(6).itertuples())
            out.append(f"**{lab}: who are the high-error participants?** ({E.method_label(pm, pf)}, k=7, top "
                       f"{HIGH_ERROR_FRAC:.0%} vs rest, BH q < 0.05, strongest first): {desc}.")
    return out


def summary_markdown(rep: Report, completeness_lines: list[str], n_boot: int) -> str:
    """Markdown summary: how to read the results, key findings, index of outputs, completeness and notes."""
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
             "- CIs reflect participant sampling only, not variability of the fitted model across training sets.",
             f"- High-error participants: top {HIGH_ERROR_FRAC:.0%} by repeat-averaged |error|. Tests: Mann-Whitney "
             "(Cliff's delta) / Fisher (odds ratio), Benjamini-Hochberg q within each comparison; exploratory.", "",
             "## Key findings", ""]
    lines += [f"{i}. {f}" for i, f in enumerate(rep.findings, 1)]
    lines += ["", "## Figures and tables", ""]
    lines += [f"- `{p.relative_to(C.ROOT) if p.is_relative_to(C.ROOT) else p}` - {t}" for p, t in rep.artefacts]
    lines += ["", "## Input completeness", ""] + [f"- {l}" for l in completeness_lines]
    if rep.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in rep.notes]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------

def main():
    """Run the whole evaluation and print the summary."""
    apply_paper_style()
    rep = Report(C.FIGURES_DIR, C.RESULTS_DIR / "evaluation")
    reg, clf = load_predictions(C.PREDICTIONS_DIR)
    comp = completeness(reg)
    print("\n".join(comp))
    hparams = C.RESULTS_DIR / "models" / "hparams.csv"
    if hparams.exists():
        reg, clf = add_inner_cv_selection(reg, clf, pd.read_csv(hparams), rep)
    else:
        rep.notes.append(f"{hparams} not found: no inner-CV selected method.")
    boot = E.Bootstrap.make(load_targets()["user_id"], n_boot=N_BOOT)
    methods = E.sorted_methods(reg)

    _, _, summary = regression_summary(reg, boot, rep)
    fig_error_vs_days(summary, methods, rep)
    fig_gap_curves(summary, rep)
    for t in TARGETS:
        fig_agreement(reg, t, rep)
    main_table(summary, methods, rep)
    print("regression metrics done")

    pe, conc, chars, trimmed = error_concentration(reg, rep)
    print("error concentration done")
    rep.findings = key_findings(summary, conc, chars, trimmed, N_BOOT)
    print(summary_markdown(rep, comp, N_BOOT))


if __name__ == "__main__":
    main()