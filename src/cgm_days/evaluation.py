"""Evaluation of out-of-fold predictions: metrics, participant bootstrap and figures."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve

from . import config as C
from .stats import bootstrap_indices

# ---------------------------------------------------------------------------
# Methods, labels and style
# ---------------------------------------------------------------------------

MODEL_ORDER = ["population_mean", "population_prevalence", "direct", "direct_cv_score", "calibrated_direct",
               "ridge", "logistic", "random_forest", "lightgbm", "selected"]
MODEL_LABELS = {
    "population_mean": "Population mean",
    "population_prevalence": "Training prevalence",
    "direct": "Direct",
    "direct_cv_score": "Direct CV score",
    "calibrated_direct": "Calibrated direct",
    "ridge": "Ridge",
    "logistic": "Logistic (L2)",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM",
    "selected": "Inner-CV selected",
}
# Okabe-Ito hues (checked for colour-vision deficiency); the population baselines
# are deliberately achromatic. Classification methods share the colour of their
# regression analogue. Markers give a second, colour-free encoding.
MODEL_COLORS = {
    "population_mean": "#7F7F7F", "population_prevalence": "#7F7F7F",
    "direct": "#D55E00", "direct_cv_score": "#D55E00",
    "calibrated_direct": "#E69F00",
    "ridge": "#0072B2", "logistic": "#0072B2",
    "random_forest": "#009E73",
    "lightgbm": "#CC79A7",
    "selected": "#000000",
}
MODEL_MARKERS = {"population_mean": "", "population_prevalence": "", "direct": "o", "direct_cv_score": "o",
                 "calibrated_direct": "s", "ridge": "D", "logistic": "D", "random_forest": "^", "lightgbm": "v",
                 "selected": "*"}
FEATURE_SET_ORDER = ["none", "single", "cgm", "cgm+covariates", "inner-cv"]
FEATURE_SET_LABELS = {"none": "", "single": "", "cgm": "CGM", "cgm+covariates": "CGM+cov.", "inner-cv": ""}
FEATURE_SET_LINESTYLES = {"none": ":", "single": "-", "cgm": "-", "cgm+covariates": "--", "inner-cv": "-"}

# Reference baseline (the input window's own mean / CV) and the primary learned
# model, declared a priori (not chosen on test folds), per task.
BASELINE = ("direct", "single")
PRIMARY = ("ridge", "cgm")
BASELINE_CLF = ("direct_cv_score", "single")
PRIMARY_CLF = ("logistic", "cgm")
SELECTED = ("selected", "inner-cv")
# Methods shown in the main figures (all methods appear in the tables and appendix figures).
HEADLINE = [("population_mean", "none"), BASELINE, ("calibrated_direct", "single"), PRIMARY, SELECTED]
HEADLINE_CLF = [BASELINE_CLF, ("calibrated_direct", "single"), PRIMARY_CLF, SELECTED]

TARGET_LABELS = {"ref_mean": "Mean glucose", "ref_cv": "Glucose CV"}
TARGET_NOUNS = {"ref_mean": "mean glucose", "ref_cv": "glucose CV"}  # mid-sentence form (keeps "CV" upper case)
TARGET_UNITS = {"ref_mean": "mmol/L", "ref_cv": "% points"}
METHOD_COLS = ["model", "feature_set"]


def method_key(model: str, feature_set: str) -> str:
    """String id of a method (model, feature set), e.g. 'ridge|cgm'."""
    return f"{model}|{feature_set}"


def method_label(model: str, feature_set: str) -> str:
    """Readable name of a method for figures and tables, e.g. 'Ridge (CGM+cov.)'."""
    fs = FEATURE_SET_LABELS.get(feature_set, feature_set)
    return f"{MODEL_LABELS.get(model, model)} ({fs})" if fs else MODEL_LABELS.get(model, model)


def method_style(model: str, feature_set: str) -> dict:
    """Matplotlib style of a method: label, colour, marker and line style.

    Gives each method the same appearance in every figure (colours in MODEL_COLORS,
    line style by feature set).

    Returns:
        dict: keyword arguments for ax.plot.
    """
    return {"label": method_label(model, feature_set), "color": MODEL_COLORS.get(model, "#000000"),
            "marker": MODEL_MARKERS.get(model, "o"), "linestyle": FEATURE_SET_LINESTYLES.get(feature_set, "-")}


def method_sort_key(model: str, feature_set: str) -> tuple:
    """Sort key that puts baselines first, then learned models (MODEL_ORDER, FEATURE_SET_ORDER)."""
    mi = MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER)
    fi = FEATURE_SET_ORDER.index(feature_set) if feature_set in FEATURE_SET_ORDER else len(FEATURE_SET_ORDER)
    return mi, fi, model, feature_set


def sorted_methods(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Distinct (model, feature_set) pairs present in `df`, in the canonical order.

    Parameters:
        df (DataFrame): table with columns model and feature_set.

    Returns:
        list[tuple[str, str]]: the methods, baselines first.
    """
    pairs = df[METHOD_COLS].drop_duplicates().itertuples(index=False, name=None)
    return sorted(pairs, key=lambda p: method_sort_key(*p))


def axis_label(target: str, what: str = "MAE") -> str:
    """Axis label with units, e.g. 'MAE of mean glucose (mmol/L)'.

    Parameters:
        target (str): "ref_mean" or "ref_cv".
        what (str): name of the metric.
    """
    return f"{what} of {TARGET_NOUNS[target]} ({TARGET_UNITS[target]})"


# ---------------------------------------------------------------------------
# Model selection without test data
# ---------------------------------------------------------------------------

SPLIT_COLS = ["target", "k", "gap", "repeat", "fold"]


def inner_cv_selection(pred: pd.DataFrame, hparams: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predictions of the method with the best inner-CV score, chosen separately for each outer split.

    The choice uses only the inner score computed on the outer training
    participants, never the test fold, so the "selected" method is a fair
    competitor. Methods without an inner score are not candidates. The score of a
    tuned model is the best over its grid, hence slightly optimistic.

    Parameters:
        pred (DataFrame): out-of-fold predictions of all methods.
        hparams (DataFrame): one inner_score per method and outer split
            (higher is better: negative MAE or negative log-loss).

    Returns:
        tuple: (predictions of the chosen methods relabelled as SELECTED,
        table of the choices, one row per outer split).
    """
    hp = hparams.dropna(subset=["inner_score"])
    hp = hp[hp["target"].isin(pred["target"].unique())]
    best = hp.loc[hp.groupby(SPLIT_COLS)["inner_score"].idxmax(), SPLIT_COLS + METHOD_COLS + ["inner_score"]]
    chosen = pred.merge(best[SPLIT_COLS + METHOD_COLS], on=SPLIT_COLS + METHOD_COLS)
    chosen = chosen.assign(model=SELECTED[0], feature_set=SELECTED[1])
    return chosen, best.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Regression metrics from sufficient statistics
# ---------------------------------------------------------------------------

MOMENTS = ["n", "e", "ae", "e2", "y", "p", "y2", "p2", "yp"]
REGRESSION_METRICS = ["mae", "rmse", "bias", "sd_err", "loa_low", "loa_high", "r2", "pearson_r", "ccc"]
Z_LOA = 1.96


def row_moments(y_true, y_pred) -> np.ndarray:
    """Per-row contributions to the nine sums in MOMENTS.

    For each prediction: 1, error, |error|, error^2, y, p, y^2, p^2 and y*p. All
    regression metrics can be computed from the sums of these columns, which makes
    the bootstrap a simple matrix product.

    Parameters:
        y_true, y_pred (array-like): true and predicted values.

    Returns:
        ndarray: (n_rows, 9) matrix.
    """
    y, p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    e = p - y
    return np.column_stack([np.ones_like(y), e, np.abs(e), e ** 2, y, p, y ** 2, p ** 2, y * p])


def metrics_from_moments(m: np.ndarray) -> dict[str, np.ndarray]:
    """Regression metrics from summed moments (last axis ordered as MOMENTS).

    Returns MAE, RMSE, bias (mean of pred - true), SD of the error, Bland-Altman 95%
    limits of agreement (bias +/- 1.96 SD), R^2 (1 - MSE / Var(y)), Pearson r and
    Lin's concordance correlation coefficient (agreement with the identity line).
    Works on any leading shape, e.g. one row per bootstrap replicate.

    Returns:
        dict: metric name -> array.
    """
    m = np.asarray(m, dtype=float)
    n, se, sae, se2, sy, sp, sy2, sp2, syp = np.moveaxis(m, -1, 0)
    bias, mse = se / n, se2 / n
    sd_err = np.sqrt(np.maximum(se2 - n * bias ** 2, 0) / (n - 1))
    my, mp = sy / n, sp / n
    vy, vp = sy2 / n - my ** 2, sp2 / n - mp ** 2
    cov = syp / n - my * mp
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(vy * vp)
        ccc = 2 * cov / (vy + vp + (my - mp) ** 2)
        r2 = 1 - mse / vy
    return {"mae": sae / n, "rmse": np.sqrt(mse), "bias": bias, "sd_err": sd_err,
            "loa_low": bias - Z_LOA * sd_err, "loa_high": bias + Z_LOA * sd_err,
            "r2": r2, "pearson_r": r, "ccc": ccc}


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """All regression metrics (see metrics_from_moments) for one set of predictions.

    Returns:
        dict: metric name -> float.
    """
    return {k: float(v) for k, v in metrics_from_moments(row_moments(y_true, y_pred).sum(0)).items()}


def grouped_regression_metrics(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Regression metrics for each group of rows, e.g. per method x window x fold.

    Parameters:
        df (DataFrame): predictions with columns y_true and y_pred.
        by (list[str]): grouping columns.

    Returns:
        DataFrame: one row per group with the metrics and the number of rows n.
    """
    mom = pd.DataFrame(row_moments(df["y_true"], df["y_pred"]), columns=MOMENTS, index=df.index)
    sums = mom.groupby([df[c] for c in by], sort=True).sum()
    out = pd.DataFrame(metrics_from_moments(sums.to_numpy()), index=sums.index)
    out["n"] = sums["n"].astype(int)
    return out.reset_index()


# ---------------------------------------------------------------------------
# Participant bootstrap
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Bootstrap:
    """Participant resampling plan shared by all analyses, so that bootstrap replicates are paired.

    weights[b, i] is the number of times participant user_ids[i] is drawn in
    replicate b. All repeats of a participant are resampled together.
    """
    user_ids: np.ndarray
    weights: np.ndarray

    @classmethod
    def make(cls, user_ids, n_boot: int = 1000, seed: int = C.RANDOM_SEED) -> "Bootstrap":
        """Build the plan over the sorted unique `user_ids`.

        Uses stats.bootstrap_indices with the same seed, so the resamples match those
        of the statistical baselines.

        Parameters:
            user_ids (array-like): participant ids.
            n_boot (int): number of replicates.
            seed (int): random seed.

        Returns:
            Bootstrap: the resampling plan.
        """
        ids = np.sort(np.unique(np.asarray(user_ids)))
        idx = bootstrap_indices(len(ids), n_boot, seed)
        w = np.stack([np.bincount(row, minlength=len(ids)) for row in idx]).astype(float)
        return cls(ids, w)

    @property
    def n_boot(self) -> int:
        """Number of bootstrap replicates."""
        return self.weights.shape[0]

    def row_weights(self, user_id) -> np.ndarray:
        """Bootstrap weights of individual prediction rows, given their participant.

        Parameters:
            user_id (array-like): participant of each row.

        Returns:
            ndarray: (n_boot, n_rows) weights.

        Raises:
            ValueError: if a participant is not part of the plan.
        """
        idx = np.searchsorted(self.user_ids, np.asarray(user_id))
        if not np.array_equal(self.user_ids[np.minimum(idx, len(self.user_ids) - 1)], np.asarray(user_id)):
            raise ValueError("rows contain participants absent from the bootstrap plan")
        return self.weights[:, idx]


def bootstrap_regression(df: pd.DataFrame, by: list[str], boot: Bootstrap) -> pd.DataFrame:
    """Bootstrap replicates of the regression metrics for each group.

    Moments are summed per participant (over their repeats), then each replicate is
    weights[b] @ moments followed by metrics_from_moments.

    Parameters:
        df (DataFrame): predictions with user_id, y_true, y_pred and the `by` columns.
        by (list[str]): grouping columns (e.g. target, method, window).
        boot (Bootstrap): shared resampling plan.

    Returns:
        DataFrame: long table with the `by` columns, boot (replicate number) and
        the metrics.
    """
    mom = pd.DataFrame(row_moments(df["y_true"], df["y_pred"]), columns=MOMENTS, index=df.index)
    per_user = mom.groupby([df[c] for c in by] + [df["user_id"]], sort=True).sum()
    frames = []
    for key, g in per_user.groupby(level=list(range(len(by))), sort=True):
        m = g.droplevel(list(range(len(by)))).reindex(boot.user_ids, fill_value=0.0).to_numpy()
        res = pd.DataFrame(metrics_from_moments(boot.weights @ m))
        res = res.assign(**dict(zip(by, key if isinstance(key, tuple) else (key,))), boot=np.arange(boot.n_boot))
        frames.append(res[by + ["boot"] + REGRESSION_METRICS])
    return pd.concat(frames, ignore_index=True)


def add_ci(point: pd.DataFrame, boot_df: pd.DataFrame, by: list[str], metrics: list[str],
           alpha: float = 0.05) -> pd.DataFrame:
    """Add percentile confidence intervals (<metric>_lo, <metric>_hi) to point estimates.

    Parameters:
        point (DataFrame): point estimates, one row per group.
        boot_df (DataFrame): bootstrap replicates (output of bootstrap_regression).
        by (list[str]): grouping columns shared by both tables.
        metrics (list[str]): metrics to add CIs for.
        alpha (float): 1 - confidence level.

    Returns:
        DataFrame: `point` with the CI columns added.
    """
    q = boot_df.groupby(by)[metrics].quantile([alpha / 2, 1 - alpha / 2]).unstack()
    q.columns = [f"{m}_{'lo' if p < 0.5 else 'hi'}" for m, p in q.columns]
    return point.merge(q.reset_index(), on=by, how="left")


def paired_difference(boot_df: pd.DataFrame, point: pd.DataFrame, by: list[str], contrast: str | list[str],
                      reference: dict, metric: str = "mae", alpha: float = 0.05) -> pd.DataFrame:
    """Paired bootstrap of metric(group) - metric(reference group) within strata.

    The difference is computed replicate by replicate, which is what tells whether
    two methods (or two input lengths) really differ; overlapping separate CIs do
    not. `contrast` columns vary between the compared groups (e.g. METHOD_COLS, or
    ['k']); `reference` fixes their values for the reference group; the other `by`
    columns define the strata (e.g. target x window).

    Returns:
        DataFrame: point difference, its percentile CI (diff_lo, diff_hi) and a
        two-sided bootstrap p-value.
    """
    contrast = [contrast] if isinstance(contrast, str) else list(contrast)
    strata = [c for c in by if c not in contrast]
    is_ref = np.logical_and.reduce([boot_df[c] == v for c, v in reference.items()])
    ref_boot = boot_df.loc[is_ref, strata + ["boot", metric]].rename(columns={metric: "ref"})
    d = boot_df[by + ["boot", metric]].merge(ref_boot, on=strata + ["boot"])
    d["diff"] = d[metric] - d["ref"]
    keys = [d[c] for c in by]
    g = d.groupby(keys)["diff"]
    tails = pd.concat([(d["diff"] <= 0).groupby(keys).mean(), (d["diff"] >= 0).groupby(keys).mean()], axis=1)
    out = pd.DataFrame({"diff_lo": g.quantile(alpha / 2), "diff_hi": g.quantile(1 - alpha / 2),
                        "p_value": np.minimum(1.0, 2 * tails.min(axis=1))})
    is_ref_pt = np.logical_and.reduce([point[c] == v for c, v in reference.items()])
    ref_pt = point.loc[is_ref_pt, strata + [metric]].rename(columns={metric: "ref"})
    pt = point[by + [metric]].merge(ref_pt, on=strata)
    pt["diff"] = pt[metric] - pt["ref"]
    return pt[by + ["diff"]].merge(out.reset_index(), on=by)


# ---------------------------------------------------------------------------
# Classification metrics (weighted, vectorised over bootstrap replicates)
# ---------------------------------------------------------------------------

CLASSIFICATION_METRICS = ["roc_auc", "pr_auc", "sensitivity", "specificity", "brier", "prevalence"]


def _ranking_metrics(y: np.ndarray, score: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted ROC-AUC and average precision, one value per row of weights `w`.

    Tied scores are grouped: ROC-AUC counts ties as 1/2 (Mann-Whitney) and average
    precision follows sklearn's step-wise definition.

    Parameters:
        y (ndarray): 0/1 labels.
        score (ndarray): classifier scores (higher = more likely positive).
        w (ndarray): (n_rep, n) row weights, e.g. bootstrap weights.

    Returns:
        tuple: (roc_auc, average_precision), arrays of length n_rep.
    """
    order = np.argsort(-score, kind="mergesort")
    y, score, w = y[order], score[order], w[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(score) != 0) + 1]
    pos = np.add.reduceat(w * y, starts, axis=1)
    neg = np.add.reduceat(w * (1 - y), starts, axis=1)
    n_pos, n_neg = pos.sum(1), neg.sum(1)
    fp = neg.cumsum(1)
    auc = (pos * (n_neg[:, None] - fp + 0.5 * neg)).sum(1) / (n_pos * n_neg)
    tp = pos.cumsum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    ap = (pos * precision).sum(1) / n_pos
    return auc, ap


def classification_metrics(y_true, score, y_pred, is_probability: bool, weights=None) -> dict[str, np.ndarray]:
    """Metrics of the high-CV classification task.

    ROC-AUC, PR-AUC (average precision), sensitivity and specificity of the hard
    labels `y_pred`, Brier score (NaN for scores that are not probabilities) and
    prevalence. `weights` evaluates many bootstrap replicates at once; by default
    every row has weight 1.

    Returns:
        dict: metric name -> array (one value per row of weights).
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(score, dtype=float)
    yhat = np.asarray(y_pred, dtype=float)
    w = np.ones((1, len(y))) if weights is None else np.atleast_2d(weights)
    auc, ap = _ranking_metrics(y, s, w)
    n_pos, n_neg = w @ y, w @ (1 - y)
    brier = (w @ (s - y) ** 2) / w.sum(1) if is_probability else np.full(len(w), np.nan)
    return {"roc_auc": auc, "pr_auc": ap, "sensitivity": (w @ (y * yhat)) / n_pos,
            "specificity": (w @ ((1 - y) * (1 - yhat))) / n_neg, "brier": brier, "prevalence": n_pos / w.sum(1)}


def classification_table(df: pd.DataFrame, by: list[str], boot: Bootstrap | None = None) -> pd.DataFrame:
    """Classification metrics for each group, with participant-bootstrap CIs if `boot` is given.

    Parameters:
        df (DataFrame): classification predictions (user_id, y_true, y_prob, y_pred,
            is_probability and the `by` columns).
        by (list[str]): grouping columns.
        boot (Bootstrap, optional): shared resampling plan.

    Returns:
        DataFrame: one row per group.
    """
    rows = []
    for key, g in df.groupby(by, sort=True):
        args = (g["y_true"], g["y_prob"], g["y_pred"], bool(g["is_probability"].iloc[0]))
        row = dict(zip(by, key))
        row.update({k: float(v[0]) for k, v in classification_metrics(*args).items()})
        if boot is not None:
            reps = classification_metrics(*args, weights=boot.row_weights(g["user_id"]))
            for k, v in reps.items():
                row[f"{k}_lo"], row[f"{k}_hi"] = np.nanquantile(v, [0.025, 0.975]) if np.isfinite(v).any() else (np.nan,) * 2
        rows.append(row)
    return pd.DataFrame(rows)


def reliability_curve(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Calibration curve: mean predicted probability versus observed frequency, in quantile bins.

    Returns:
        DataFrame: columns mean_predicted and observed, one row per bin.
    """
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted": mean_pred, "observed": frac_pos})


# ---------------------------------------------------------------------------
# Error concentration across participants
# ---------------------------------------------------------------------------

def participant_errors(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Error of each participant averaged over the outer repeats.

    Parameters:
        df (DataFrame): predictions with user_id, y_true, y_pred and the `by` columns.
        by (list[str]): grouping columns (e.g. target, method, window).

    Returns:
        DataFrame: one row per group and participant with y_true, y_pred, error,
        abs_error and sq_error.
    """
    e = df["y_pred"] - df["y_true"]
    tmp = df[by + ["user_id", "y_true"]].assign(y_pred=df["y_pred"], error=e, abs_error=e.abs(), sq_error=e ** 2)
    return tmp.groupby(by + ["user_id"], as_index=False)[["y_true", "y_pred", "error", "abs_error", "sq_error"]].mean()


def lorenz_curve(errors) -> tuple[np.ndarray, np.ndarray]:
    """Lorenz curve of the errors: share of the total error versus share of participants.

    Participants are sorted by decreasing error, so the curve shows how much of the
    error is carried by the worst-predicted participants.

    Returns:
        tuple: (x, y) arrays starting at 0.
    """
    e = np.sort(np.asarray(errors, dtype=float))[::-1]
    x = np.arange(len(e) + 1) / len(e)
    y = np.r_[0, np.cumsum(e)] / e.sum()
    return x, y


def top_share(errors, frac: float) -> float:
    """Share of the total error carried by the fraction `frac` of participants with the largest error."""
    e = np.sort(np.asarray(errors, dtype=float))[::-1]
    n = max(1, int(round(frac * len(e))))
    return float(e[:n].sum() / e.sum())


def gini(errors) -> float:
    """Gini coefficient of the errors: 0 if spread equally, close to 1 if one participant has all of it."""
    e = np.sort(np.asarray(errors, dtype=float))
    n = len(e)
    return float((2 * np.arange(1, n + 1) - n - 1) @ e / (n * e.sum()))


def top_set(errors: pd.Series, frac: float) -> set:
    """Index labels of the fraction `frac` of largest values of `errors` (e.g. worst-predicted participants)."""
    n = max(1, int(round(frac * len(errors))))
    return set(errors.nlargest(n).index)


def jaccard(a: set, b: set) -> float:
    """Jaccard index |a & b| / |a | b| of two sets (e.g. overlap of worst-predicted participants)."""
    return len(a & b) / len(a | b) if a | b else np.nan


def cliffs_delta(x, y) -> float:
    """Cliff's delta effect size: P(X > Y) - P(X < Y), between -1 and 1.

    Computed from the Mann-Whitney U statistic.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    u = stats.mannwhitneyu(x, y).statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def benjamini_hochberg(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), to control the false discovery rate.

    NaN p-values are kept as NaN.
    """
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = stats.false_discovery_control(p[ok], method="bh")
    return q


def compare_groups(df: pd.DataFrame, flag: str, variables: list[str]) -> pd.DataFrame:
    """Compare flagged rows with the others on each variable (e.g. badly predicted participants).

    Binary (0/1) variables: proportions, Fisher exact test and odds ratio.
    Continuous variables: medians and means, Mann-Whitney U test and Cliff's delta
    (positive = larger in the flagged group). p-values are adjusted with
    Benjamini-Hochberg (q_value).

    Parameters:
        df (DataFrame): one row per participant.
        flag (str): boolean column defining the flagged group.
        variables (list[str]): variables to compare.

    Returns:
        DataFrame: one row per variable.
    """
    a, b = df[df[flag]], df[~df[flag]]
    rows = []
    for v in variables:
        xa, xb = a[v].dropna().astype(float), b[v].dropna().astype(float)
        if len(xa) < 2 or len(xb) < 2:
            continue
        binary = set(np.unique(df[v].dropna().astype(float))) <= {0.0, 1.0}
        if binary:
            table = [[xa.sum(), len(xa) - xa.sum()], [xb.sum(), len(xb) - xb.sum()]]
            odds, p = stats.fisher_exact(table)
            rows.append({"variable": v, "kind": "binary", "flagged": xa.mean(), "rest": xb.mean(),
                         "flagged_mean": xa.mean(), "rest_mean": xb.mean(),
                         "effect": odds, "effect_name": "odds_ratio", "p_value": p})
        else:
            p = stats.mannwhitneyu(xa, xb).pvalue
            rows.append({"variable": v, "kind": "continuous", "flagged": xa.median(), "rest": xb.median(),
                         "flagged_mean": xa.mean(), "rest_mean": xb.mean(),
                         "effect": cliffs_delta(xa, xb), "effect_name": "cliffs_delta", "p_value": p})
    out = pd.DataFrame(rows)
    out["n_flagged"], out["n_rest"] = len(a), len(b)
    out["q_value"] = benjamini_hochberg(out["p_value"])
    return out


# ---------------------------------------------------------------------------
# Minimum number of days
# ---------------------------------------------------------------------------

def smallest_k(ks, ok, sustained: bool = True) -> float:
    """Smallest input length k for which the criterion `ok` holds (NaN if none).

    With `sustained`, `ok` must also hold for every longer k, so that a lucky early
    success followed by failures does not count. Used to report the minimum number
    of days that meets the agreed error tolerance.

    Parameters:
        ks (array-like): input lengths.
        ok (array-like of bool): whether the criterion holds for each k.
        sustained (bool): require the criterion for all longer k as well.

    Returns:
        float: the smallest k, or NaN.
    """
    ks, ok = np.asarray(ks), np.asarray(ok, dtype=bool)
    order = np.argsort(ks)
    ks, ok = ks[order], ok[order]
    if sustained:
        ok = np.logical_and.accumulate(ok[::-1])[::-1]
    return float(ks[ok][0]) if ok.any() else np.nan


# ---------------------------------------------------------------------------
# Figures and tables
# ---------------------------------------------------------------------------

def save_figure(fig, name: str, fig_dir=C.FIGURES_DIR) -> list:
    """Save `fig` as <fig_dir>/<name>.pdf and .png (default figures/), then close it.

    Returns:
        list: paths of the saved files.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [fig_dir / f"{name}.{ext}" for ext in ("pdf", "png")]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def format_ci(est, lo, hi, digits: int = 2) -> str:
    """Format an estimate with its CI as 'est [lo, hi]' ('--' if the estimate is not finite)."""
    if not np.isfinite(est):
        return "--"
    return f"{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def to_latex_table(df: pd.DataFrame, caption: str, label: str, col_format: str | None = None) -> str:
    """Minimal LaTeX table (booktabs style) for the report; cells must already be formatted strings.

    Parameters:
        df (DataFrame): table to export.
        caption (str): LaTeX caption.
        label (str): LaTeX label.
        col_format (str, optional): column format (default: all left-aligned).

    Returns:
        str: LaTeX code of the table.
    """
    def esc(s) -> str:
        return str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace(">", r"$>$")

    col_format = col_format or "l" * df.shape[1]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{col_format}}}", r"\toprule", " & ".join(esc(c) for c in df.columns) + r" \\",
             r"\midrule"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"