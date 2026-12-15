"""Model zoo and nested cross-validation for predicting reference-period glucose.

Every model is evaluated on the frozen outer participant splits (`data.load_splits`):
for repeat r and fold f, the test set is fold f of repeat r and the training set
is every other fold of the same repeat. Within each outer training set,
hyper-parameters are tuned by an inner 5-fold participant-level CV with a fixed
seed (shared by all models of a split, so they see identical inner folds); the
selected configuration is refitted on the whole outer training set and
predicts the outer test fold. All preprocessing (median imputation,
standardisation) lives inside sklearn Pipelines and is therefore fitted on
training folds only.

Tasks
- Regression of `ref_mean` (mmol/L) and `ref_cv` (%).
- Classification of `high_cv` = ref_cv >= the 75th percentile of ref_cv in the
  outer *training* set (recomputed per split; the value is stored as `cutoff`).

Feature sets
- 'none':   no input (population baselines).
- 'single': the input statistic matching the target (input mean for ref_mean,
            input CV for ref_cv and high_cv).
- 'cgm':    all CGM features of the input window (columns that are undefined by
            design for the window, e.g. between-day features at k=1, are dropped).
- 'cgm+covariates': 'cgm' plus age, sex, BMI and waist-hip ratio.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             mean_absolute_error, r2_score, roc_auc_score, roc_curve,
                             root_mean_squared_error)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import load_participants, load_splits
from .features import load_features, load_targets

SEED = C.RANDOM_SEED
REGRESSION_TARGETS = ("ref_mean", "ref_cv")
CLASSIFICATION_TARGET = "high_cv"
DIRECT_FEATURE = {"ref_mean": "mean", "ref_cv": "cv", CLASSIFICATION_TARGET: "cv"}
COVARIATES = ["age", "is_female", "bmi", "waist_hip_ratio"]
# Start-year indicators (sensitivity analysis only). 2019 is the reference level;
# the 6 participants who started in late 2018 are pooled with it.
START_YEARS = (2020, 2021, 2022, 2023)
YEAR_COLUMNS = [f"start_{year}" for year in START_YEARS]
YEAR_SUFFIX = "+year"
FEATURE_SETS = ("none", "single", "cgm", "cgm+covariates", "single+year", "cgm+covariates+year")
HIGH_CV_QUANTILE = 0.75
N_INNER_FOLDS = 5
REGRESSION_SCORING = "neg_mean_absolute_error"
CLASSIFICATION_SCORING = "neg_log_loss"
IMPORTANCE_WINDOWS = ((1, 0), (7, 0))
N_PERMUTATION_REPEATS = 10

# Hyper-parameter grids (searched exhaustively by the inner CV).
RIDGE_GRID = {"alpha": np.logspace(-2, 4, 13).tolist()}
LOGISTIC_GRID = {"C": np.logspace(-3, 2, 11).tolist()}
RF_GRID = {"max_features": [0.2, 0.5], "min_samples_leaf": [3, 10, 25]}
LGBM_GRID = {"n_estimators": [50, 100, 200], "num_leaves": [2, 4, 15]}
# CV is right-skewed: let the inner CV choose between modelling CV or log(CV).
LOG_TARGET_GRID = {"ref_mean": [False], "ref_cv": [False, True]}

# Fixed (non-tuned) settings.
RF_FIXED = {"n_estimators": 100, "random_state": SEED, "n_jobs": 1}
LGBM_FIXED = {"learning_rate": 0.05, "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": SEED, "n_jobs": 1, "verbose": -1}
LOGISTIC_FIXED = {"max_iter": 5000}


# --------------------------------------------------------------------------- estimators

class DirectRegressor(RegressorMixin, BaseEstimator):
    """No-learning baseline: the prediction is the single input statistic itself."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.shape(X)[1]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, 0]


class DirectScoreClassifier(ClassifierMixin, BaseEstimator):
    """Rule-based baseline classifier for `high_cv` using the raw input CV as a score.

    Trains no model weights; `fit` selects the input-CV cutoff maximizing Youden's J
    on the training set, and `predict` outputs 1 if input CV >= cutoff (0 otherwise).
    """

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.n_features_in_ = np.shape(X)[1]
        self.threshold_ = youden_threshold(np.asarray(y), self.decision_function(X))
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float)[:, 0]

    def predict(self, X):
        return (self.decision_function(X) >= self.threshold_).astype(int)


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """tests whether predicting log(CV) performs better than predicting CV directly

    `log_target` is a hyper-parameter, so the inner CV decides whether the transform helps.
    """

    def __init__(self, regressor=None, log_target: bool = False):
        self.regressor = regressor
        self.log_target = log_target

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.regressor_ = clone(self.regressor).fit(X, np.log(y) if self.log_target else y)
        self.n_features_in_ = self.regressor_.n_features_in_
        return self

    def predict(self, X):
        pred = self.regressor_.predict(X)
        return np.exp(pred) if self.log_target else pred


def _pipeline(model: BaseEstimator, scale: bool) -> Pipeline:
    """Median imputation (+ standardisation for linear models) followed by `model`."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps + [("model", model)])


@dataclass(frozen=True)
class ModelSpec:
    """A model family on one feature set, with its hyper-parameter grid (empty = nothing to tune)."""

    name: str
    feature_set: str
    estimator: BaseEstimator
    grid: dict = field(default_factory=dict)

    @property
    def is_learned_multivariate(self) -> bool:
        return self.feature_set in ("cgm", "cgm+covariates")


def _prefixed(grid: dict, prefix: str) -> dict:
    """Add a prefix to every hyper-parameter name in `grid`, for use with sklearn Pipelines."""
    return {f"{prefix}{name}": values for name, values in grid.items()}


def _regression_model(model: BaseEstimator, grid: dict, scale: bool, log_grid: list[bool]) -> tuple:
    """Pipeline + grid for a regressor wrapped in LogTargetRegressor."""
    estimator = _pipeline(LogTargetRegressor(model), scale)
    return estimator, _prefixed(grid, "model__regressor__") | {"model__log_target": log_grid}


def regression_specs(target: str) -> list[ModelSpec]:
    """Every regression model evaluated for `target` ('ref_mean' or 'ref_cv')."""
    log_grid = LOG_TARGET_GRID[target]
    specs = [
        ModelSpec("population_mean", "none", DummyRegressor(strategy="mean")),
        ModelSpec("direct", "single", DirectRegressor()),
        ModelSpec("calibrated_direct", "single", LinearRegression()),
    ]
    for fs in ("cgm", "cgm+covariates"):
        specs.append(ModelSpec("ridge", fs, *_regression_model(Ridge(), RIDGE_GRID, True, log_grid)))
        specs.append(ModelSpec("lightgbm", fs, *_regression_model(LGBMRegressor(**LGBM_FIXED), LGBM_GRID,
                                                                  False, log_grid)))
    # Random forest is the slowest model: one feature set, no target transform.
    specs.append(ModelSpec("random_forest", "cgm", *_regression_model(RandomForestRegressor(**RF_FIXED), RF_GRID,
                                                                      False, [False])))
    return specs


def start_year_specs(target: str) -> list[ModelSpec]:
    """Sensitivity analysis: ridge and calibrated_direct with and without start-year indicators.

    The models without year are the benchmark's own specs (same grids), so the
    comparison isolates the effect of adding the year indicators.
    """
    base = [s for s in regression_specs(target)
            if (s.name, s.feature_set) in {("calibrated_direct", "single"), ("ridge", "cgm+covariates")}]
    return base + [replace(s, feature_set=s.feature_set + YEAR_SUFFIX) for s in base]


def classification_specs() -> list[ModelSpec]:
    """Every classifier evaluated for `high_cv`."""
    specs = [
        ModelSpec("population_prevalence", "none", DummyClassifier(strategy="prior")),
        ModelSpec("direct_cv_score", "single", DirectScoreClassifier()),
        # Logistic regression on input CV alone: a calibrated version of the direct score.
        ModelSpec("calibrated_direct", "single", _pipeline(LogisticRegression(C=np.inf, **LOGISTIC_FIXED), True)),
    ]
    for fs in ("cgm", "cgm+covariates"):
        specs.append(ModelSpec("logistic", fs, _pipeline(LogisticRegression(**LOGISTIC_FIXED), True),
                               _prefixed(LOGISTIC_GRID, "model__")))
        specs.append(ModelSpec("lightgbm", fs, _pipeline(LGBMClassifier(**LGBM_FIXED), False),
                               _prefixed(LGBM_GRID, "model__")))
    specs.append(ModelSpec("random_forest", "cgm", _pipeline(RandomForestClassifier(**RF_FIXED), False),
                           _prefixed(RF_GRID, "model__")))
    return specs


# --------------------------------------------------------------------------- data

def load_window(k: int, gap: int) -> tuple[pd.DataFrame, list[str]]:
    """Participant table (index user_id) with features of window (k, gap), covariates and targets.

    Returns the table and the list of usable CGM feature columns (columns that are
    entirely missing for this window length, e.g. `modd` at k=1, are dropped).
    """
    feats = load_features(k, gap).set_index("user_id")
    cgm_cols = [c for c in feats.columns if feats[c].notna().any()]
    participants = load_participants().set_index("user_id")
    covariates = participants[COVARIATES].join(start_year_indicators(participants["window_start"]))
    targets = load_targets().set_index("user_id")
    table = feats[cgm_cols].join(covariates, how="left").join(targets, how="inner")
    return table.sort_index(), cgm_cols


def start_year_indicators(window_start: pd.Series) -> pd.DataFrame:
    """One-hot start year of the CGM window (reference level: 2018-2019)."""
    year = window_start.dt.year
    return pd.DataFrame({col: (year == y).astype(float) for col, y in zip(YEAR_COLUMNS, START_YEARS)},
                        index=window_start.index)


def feature_columns(feature_set: str, target: str, cgm_cols: list[str]) -> list[str]:
    """Input columns of a feature set ('none' still passes one column; the dummy models ignore it)."""
    if feature_set.endswith(YEAR_SUFFIX):
        return feature_columns(feature_set.removesuffix(YEAR_SUFFIX), target, cgm_cols) + YEAR_COLUMNS
    if feature_set in ("none", "single"):
        return [DIRECT_FEATURE[target]]
    if feature_set == "cgm":
        return list(cgm_cols)
    if feature_set == "cgm+covariates":
        return list(cgm_cols) + COVARIATES
    raise ValueError(f"unknown feature set {feature_set!r}")


def high_cv_labels(train_cv: pd.Series, test_cv: pd.Series) -> tuple[float, np.ndarray, np.ndarray]:
    """Research cutoff (training 75th percentile of ref_cv) and the resulting 0/1 labels."""
    cutoff = float(train_cv.quantile(HIGH_CV_QUANTILE))
    return cutoff, (train_cv >= cutoff).to_numpy(int), (test_cv >= cutoff).to_numpy(int)


# --------------------------------------------------------------------------- fitting

def fit_select(spec: ModelSpec, X: pd.DataFrame, y, cv: list, scoring: str) -> tuple[BaseEstimator, dict, float]:
    """Tune `spec` by inner CV over its grid, refit on all of X; return (model, params, inner score).

    Models without a grid are still cross-validated on the same inner folds, so every
    model of a split has a comparable inner score (higher is better). The exception is
    the direct score classifier: it outputs no probabilities, so its log-loss is NaN.
    """
    if scoring == CLASSIFICATION_SCORING and not hasattr(spec.estimator, "predict_proba"):
        return clone(spec.estimator).fit(X, y), {}, np.nan
    search = GridSearchCV(clone(spec.estimator), spec.grid or {}, scoring=scoring, cv=cv, n_jobs=1, refit=True,
                          error_score="raise")
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def _clean_params(params: dict) -> str:
    """JSON string of selected hyper-parameters with pipeline prefixes removed."""
    out = {}
    for name, value in params.items():
        short = name.removeprefix("model__").removeprefix("regressor__")
        out[short] = value.item() if isinstance(value, np.generic) else value
    return json.dumps(out, sort_keys=True)


def classifier_scores(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """Positive-class probability, or the decision score for non-probabilistic models."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def youden_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Score threshold maximising Youden's J (sensitivity + specificity - 1); ties -> highest threshold."""
    fpr, tpr, thresholds = roc_curve(y, score)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def training_threshold(model: BaseEstimator, X: pd.DataFrame, y: np.ndarray, cv: list) -> float:
    """Hard-label threshold chosen on training data only.

    Uses inner-CV out-of-fold scores of the selected configuration (for the
    no-learning direct score these equal the in-sample scores), so that the
    threshold of flexible models is not tuned on over-fitted training scores.
    """
    method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
    oof = cross_val_predict(clone(model), X, y, cv=cv, method=method)
    return youden_threshold(y, oof[:, 1] if oof.ndim == 2 else oof)


def regression_importance(model: BaseEstimator, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Permutation importance on the outer test fold: increase in MAE when a feature is shuffled."""
    result = permutation_importance(model, X, y, scoring=REGRESSION_SCORING, n_repeats=N_PERMUTATION_REPEATS,
                                    random_state=SEED, n_jobs=1)
    return pd.DataFrame({"feature": X.columns, "importance": result.importances_mean,
                         "importance_sd": result.importances_std})


def ridge_coefficients(model: Pipeline, columns: list[str]) -> pd.DataFrame:
    """Ridge coefficients per standard deviation of each feature, in target units.

    With log_target=True the raw coefficients are in log units; they are converted
    to approximate target units by linearising exp() at the intercept (the mean of
    log y over the training set, since features are standardised), so that splits
    with and without the transform can be averaged. Raw values are kept as well.
    """
    wrapper = model.named_steps["model"]
    raw = wrapper.regressor_.coef_
    scale = np.exp(wrapper.regressor_.intercept_) if wrapper.log_target else 1.0
    return pd.DataFrame({"feature": columns, "coefficient": raw * scale, "coefficient_raw": raw,
                         "log_target": wrapper.log_target})


# --------------------------------------------------------------------------- one outer split

@dataclass
class SplitResult:
    """Long tables produced by one outer split (concatenated across splits by `run_benchmark`)."""

    regression: list = field(default_factory=list)
    classification: list = field(default_factory=list)
    hparams: list = field(default_factory=list)
    importance: list = field(default_factory=list)
    coefficients: list = field(default_factory=list)


def inner_folds(n: int, y_strata: np.ndarray | None = None) -> list:
    """Fixed-seed inner CV folds over the outer-training participants (stratified for classification)."""
    if y_strata is None:
        return list(KFold(N_INNER_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(n)))
    return list(StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(n), y_strata))


def _hparam_row(task: str, target: str, spec: ModelSpec, keys: dict, params: dict, score: float,
                seconds: float) -> dict:
    return {"task": task, "target": target, "model": spec.name, "feature_set": spec.feature_set, **keys,
            "params": _clean_params(params), "inner_score": score, "fit_seconds": seconds}


SpecsFn = Callable[[str], list[ModelSpec]]


def _run_regression(train, test, cgm_cols, keys, with_importance, specs_fn: SpecsFn, out: SplitResult) -> None:
    folds = inner_folds(len(train))
    for target in REGRESSION_TARGETS:
        for spec in specs_fn(target):
            cols = feature_columns(spec.feature_set, target, cgm_cols)
            start = time.perf_counter()
            model, params, score = fit_select(spec, train[cols], train[target], folds, REGRESSION_SCORING)
            seconds = time.perf_counter() - start
            ids = {"target": target, "model": spec.name, "feature_set": spec.feature_set, **keys}
            out.regression.append(pd.DataFrame({
                "user_id": test.index.to_numpy(), **ids,
                "y_true": test[target].to_numpy(float), "y_pred": model.predict(test[cols])}))
            out.hparams.append(_hparam_row("regression", target, spec, keys, params, score, seconds))
            if with_importance and spec.is_learned_multivariate:
                out.importance.append(regression_importance(model, test[cols], test[target]).assign(**ids))
                if spec.name == "ridge":
                    out.coefficients.append(ridge_coefficients(model, cols).assign(**ids))


def _run_classification(train, test, cgm_cols, keys, out: SplitResult) -> None:
    cutoff, y_train, y_test = high_cv_labels(train["ref_cv"], test["ref_cv"])
    folds = inner_folds(len(train), y_train)
    target = CLASSIFICATION_TARGET
    for spec in classification_specs():
        cols = feature_columns(spec.feature_set, target, cgm_cols)
        start = time.perf_counter()
        model, params, score = fit_select(spec, train[cols], y_train, folds, CLASSIFICATION_SCORING)
        threshold = training_threshold(model, train[cols], y_train, folds)
        seconds = time.perf_counter() - start
        scores = classifier_scores(model, test[cols])
        out.classification.append(pd.DataFrame({
            "user_id": test.index.to_numpy(), "target": target, "model": spec.name,
            "feature_set": spec.feature_set, **keys, "cutoff": cutoff, "y_true": y_test,
            "y_prob": scores, "y_pred": (scores >= threshold).astype(int),
            "is_probability": hasattr(model, "predict_proba"), "threshold": threshold}))
        out.hparams.append(_hparam_row("classification", target, spec, keys, params, score, seconds))


def run_split(table: pd.DataFrame, cgm_cols: list[str], k: int, gap: int, repeat: int, fold: int,
              test_ids: np.ndarray, with_importance: bool = False, specs_fn: SpecsFn = regression_specs,
              with_classification: bool = True) -> SplitResult:
    """Fit every model on the outer-training participants of (repeat, fold) and predict the test fold.

    `specs_fn(target)` lists the regression models (default: the full benchmark);
    `with_classification` toggles the high_cv classifiers.
    """
    is_test = table.index.isin(test_ids)
    train, test = table[~is_test], table[is_test]
    keys = {"k": k, "gap": gap, "repeat": repeat, "fold": fold}
    out = SplitResult()
    _run_regression(train, test, cgm_cols, keys, with_importance, specs_fn, out)
    if with_classification:
        _run_classification(train, test, cgm_cols, keys, out)
    return out


# --------------------------------------------------------------------------- full benchmark

def outer_splits(repeats: list[int] | None = None) -> list[tuple[int, int, np.ndarray]]:
    """(repeat, fold, test user_ids) for the frozen outer splits."""
    splits = load_splits()
    if repeats is not None:
        splits = splits[splits["repeat"].isin(repeats)]
    return [(int(r), int(f), grp["user_id"].to_numpy())
            for (r, f), grp in splits.groupby(["repeat", "fold"], sort=True)]


REGRESSION_COLUMNS = ["user_id", "target", "model", "feature_set", "k", "gap", "repeat", "fold", "y_true", "y_pred"]
CLASSIFICATION_COLUMNS = ["user_id", "target", "model", "feature_set", "k", "gap", "repeat", "fold", "cutoff",
                          "y_true", "y_prob", "y_pred", "is_probability", "threshold"]


def _concat(frames: list, columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    return df[columns] if columns else df


def run_benchmark(windows: list[tuple[int, int]], repeats: list[int] | None = None, n_jobs: int = -1,
                  verbose: int = 5, specs_fn: SpecsFn = regression_specs, with_classification: bool = True,
                  with_importance: bool = True) -> dict[str, pd.DataFrame]:
    """Run the models on every (window, outer split); one joblib task per (window, split).

    Returns long tables: 'regression', 'classification' (prediction schemas),
    'hparams', 'importance' and 'coefficients'. Importances are computed only for
    IMPORTANCE_WINDOWS (and only if `with_importance`).
    """
    from joblib import Parallel, delayed

    tables = {w: load_window(*w) for w in windows}
    tasks = [delayed(run_split)(*tables[(k, gap)], k, gap, r, f, ids,
                                with_importance and (k, gap) in IMPORTANCE_WINDOWS, specs_fn, with_classification)
             for (k, gap) in windows for r, f, ids in outer_splits(repeats)]
    results = Parallel(n_jobs=n_jobs, verbose=verbose)(tasks)
    out = {
        "regression": _concat([df for res in results for df in res.regression], REGRESSION_COLUMNS),
        "classification": _concat([df for res in results for df in res.classification], CLASSIFICATION_COLUMNS),
        "hparams": pd.DataFrame([row for res in results for row in res.hparams]),
        "importance": _concat([df for res in results for df in res.importance]),
        "coefficients": _concat([df for res in results for df in res.coefficients]),
    }
    return _set_dtypes(out)


def _set_dtypes(out: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Enforce the output schema dtypes shared with the evaluation code."""
    ints = ["user_id", "k", "gap", "repeat", "fold"]
    for name in ("regression", "classification"):
        df = out[name]
        df[ints] = df[ints].astype(int)
        df[["target", "model", "feature_set"]] = df[["target", "model", "feature_set"]].astype(str)
    out["regression"][["y_true", "y_pred"]] = out["regression"][["y_true", "y_pred"]].astype(float)
    clf = out["classification"]
    clf[["y_true", "y_pred"]] = clf[["y_true", "y_pred"]].astype(int)
    clf[["cutoff", "y_prob", "threshold"]] = clf[["cutoff", "y_prob", "threshold"]].astype(float)
    clf["is_probability"] = clf["is_probability"].astype(bool)
    return out


# --------------------------------------------------------------------------- metrics

GROUP_KEYS = ["target", "model", "feature_set", "k", "gap"]
FOLD_KEYS = GROUP_KEYS + ["repeat", "fold"]


def _regression_fold_metrics(df: pd.DataFrame) -> pd.Series:
    err = df["y_pred"] - df["y_true"]
    return pd.Series({"mae": mean_absolute_error(df["y_true"], df["y_pred"]),
                      "rmse": root_mean_squared_error(df["y_true"], df["y_pred"]),
                      "bias": err.mean(),
                      "r2": r2_score(df["y_true"], df["y_pred"])})


def _classification_fold_metrics(df: pd.DataFrame) -> pd.Series:
    y, score, pred = df["y_true"], df["y_prob"], df["y_pred"]
    is_prob = bool(df["is_probability"].iloc[0])
    return pd.Series({"roc_auc": roc_auc_score(y, score),
                      "pr_auc": average_precision_score(y, score),
                      "brier": brier_score_loss(y, score) if is_prob else np.nan,
                      "balanced_accuracy": balanced_accuracy_score(y, pred),
                      "sensitivity": pred[y == 1].mean(),
                      "specificity": 1 - pred[y == 0].mean()})


def fold_metrics(predictions: pd.DataFrame, task: str) -> pd.DataFrame:
    """One row of test-fold metrics per (target, model, feature_set, k, gap, repeat, fold)."""
    func = _regression_fold_metrics if task == "regression" else _classification_fold_metrics
    return predictions.groupby(FOLD_KEYS, sort=True).apply(func, include_groups=False).reset_index()


def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD of each metric across the outer test folds, per model/feature_set/target/window."""
    metrics = [c for c in per_fold.columns if c not in FOLD_KEYS]
    agg = per_fold.groupby(GROUP_KEYS, sort=True)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    n = per_fold.groupby(GROUP_KEYS, sort=True).size().rename("n_folds")
    return agg.join(n).reset_index()


def summarise_by_feature(per_split: pd.DataFrame, value: str) -> pd.DataFrame:
    """Mean and SD of a per-split feature quantity (importance or coefficient), ranked within each model.

    Rank 1 = largest mean absolute value within (target, model, feature_set, window).
    """
    agg = (per_split.groupby(GROUP_KEYS + ["feature"], sort=True)[value]
           .agg(["mean", "std", "count"]).add_prefix(f"{value}_").reset_index())
    agg["rank"] = (agg[f"{value}_mean"].abs().groupby([agg[c] for c in GROUP_KEYS])
                   .rank(ascending=False, method="first").astype(int))
    return agg.sort_values(GROUP_KEYS + ["rank"]).reset_index(drop=True)


def paired_comparison(per_fold: pd.DataFrame, metric: str = "mae") -> pd.DataFrame:
    """Compare each '<fs>+year' feature set with its '<fs>' counterpart, paired over outer folds.

    One row per (target, model, k, gap): mean and SD over folds of the metric
    without and with year, and of the per-fold difference (with - without).
    """
    keys = ["target", "model", "k", "gap", "repeat", "fold"]
    with_year = per_fold[per_fold["feature_set"].str.endswith(YEAR_SUFFIX)]
    without = per_fold[~per_fold["feature_set"].str.endswith(YEAR_SUFFIX)]
    paired = without.merge(with_year, on=keys, suffixes=("_without", "_with"))
    paired[f"{metric}_diff"] = paired[f"{metric}_with"] - paired[f"{metric}_without"]
    cols = [f"{metric}_without", f"{metric}_with", f"{metric}_diff"]
    agg = paired.groupby(["target", "model", "feature_set_without", "k", "gap"])[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg["n_folds"] = paired.groupby(["target", "model", "feature_set_without", "k", "gap"]).size()
    agg["frac_folds_improved"] = (paired[f"{metric}_diff"] < 0).groupby(
        [paired[c] for c in ["target", "model", "feature_set_without", "k", "gap"]]).mean()
    return agg.reset_index().rename(columns={"feature_set_without": "feature_set"})
