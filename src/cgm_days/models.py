"""Model zoo and nested cross-validation (run by scripts/04_train_models.py)."""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             mean_absolute_error, r2_score, roc_auc_score, roc_curve,
                             root_mean_squared_error)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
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
FEATURE_SETS = ("none", "single", "cgm", "cgm+covariates")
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
# Small neural network (MLP): fixed settings and grid searched by the inner CV
# (network size fixed to one hidden layer of 16 units; weight decay alpha tuned).
MLP_FIXED = {"hidden_layer_sizes": (16,), "solver": "adam", "learning_rate_init": 1e-3, "early_stopping": True,
             "validation_fraction": 0.15, "n_iter_no_change": 20, "max_iter": 2000, "random_state": SEED}
MLP_GRID = {"alpha": [0.1, 1.0, 10.0]}


# --------------------------------------------------------------------------- estimators

class DirectRegressor(RegressorMixin, BaseEstimator):
    """Baseline without learning: the prediction is the input statistic itself.

    With the 'single' feature set, the input mean predicts the future mean and the
    input CV predicts the future CV (required baseline of the project guide).
    """

    def fit(self, X, y=None):
        """Nothing to learn; only stores the number of input columns."""
        self.n_features_in_ = np.shape(X)[1]
        return self

    def predict(self, X):
        """Return the first (and only) input column as the prediction."""
        return np.asarray(X, dtype=float)[:, 0]


class DirectScoreClassifier(ClassifierMixin, BaseEstimator):
    """Rule-based baseline for high_cv that uses the raw input CV as a score.

    No weights are learned: fit only chooses the input-CV cutoff that maximises
    Youden's J on the training participants, and predict outputs 1 if the input CV
    is at or above that cutoff.
    """

    def fit(self, X, y):
        """Choose the cutoff on the training data (youden_threshold)."""
        self.classes_ = np.unique(y)
        self.n_features_in_ = np.shape(X)[1]
        self.threshold_ = youden_threshold(np.asarray(y), self.decision_function(X))
        return self

    def decision_function(self, X):
        """Score of each participant: the input CV (first column)."""
        return np.asarray(X, dtype=float)[:, 0]

    def predict(self, X):
        """Hard label: 1 if the score is at or above the fitted cutoff, else 0."""
        return (self.decision_function(X) >= self.threshold_).astype(int)


class LogTargetRegressor(RegressorMixin, BaseEstimator):
    """Wrapper that fits a regressor on y or on log(y), and returns predictions on the original scale.

    log_target is treated as a hyper-parameter: the inner CV decides whether the
    log transform helps (useful for the right-skewed CV).
    """

    def __init__(self, regressor=None, log_target: bool = False):
        self.regressor = regressor
        self.log_target = log_target

    def fit(self, X, y):
        """Fit a copy of `regressor` on y, or on log(y) if log_target is True."""
        y = np.asarray(y, dtype=float)
        self.regressor_ = clone(self.regressor).fit(X, np.log(y) if self.log_target else y)
        self.n_features_in_ = self.regressor_.n_features_in_
        return self

    def predict(self, X):
        """Predict, then apply exp() if the model was fitted on log(y)."""
        pred = self.regressor_.predict(X)
        return np.exp(pred) if self.log_target else pred


class QuietMLPRegressor(MLPRegressor):
    """sklearn MLPRegressor that hides convergence warnings.

    Early stopping usually ends training; the remaining warnings (thousands across
    the benchmark) carry no information here.
    """

    def fit(self, X, y):
        """Fit the network with ConvergenceWarning silenced."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return super().fit(X, y)


def _pipeline(model: BaseEstimator, scale: bool) -> Pipeline:
    """Pipeline: median imputation, then standardisation if `scale`, then `model`.

    Linear models (ridge, logistic) need standardised features; tree models do not.
    Inside the CV, these steps are fitted on training participants only.

    Returns:
        Pipeline: the full estimator.
    """
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps + [("model", model)])


@dataclass(frozen=True)
class ModelSpec:
    """One model family on one feature set, with its hyper-parameter grid (empty = nothing to tune)."""

    name: str
    feature_set: str
    estimator: BaseEstimator
    grid: dict = field(default_factory=dict)

    @property
    def is_learned_multivariate(self) -> bool:
        """True for models that learn from many features ('cgm' or 'cgm+covariates')."""
        return self.feature_set in ("cgm", "cgm+covariates")


def _prefixed(grid: dict, prefix: str) -> dict:
    """Add `prefix` to every hyper-parameter name of `grid`, as sklearn Pipelines require.

    Example: {"alpha": [...]} -> {"model__regressor__alpha": [...]}.
    """
    return {f"{prefix}{name}": values for name, values in grid.items()}


def _regression_model(model: BaseEstimator, grid: dict, scale: bool, log_grid: list[bool]) -> tuple:
    """Wrap a regressor in LogTargetRegressor and a Pipeline, and build its grid.

    Returns:
        tuple: (estimator, grid) where the grid includes the log_target choice.
    """
    estimator = _pipeline(LogTargetRegressor(model), scale)
    return estimator, _prefixed(grid, "model__regressor__") | {"model__log_target": log_grid}


def mlp_pipeline() -> Pipeline:
    """Median imputation, standardised inputs and an MLP trained on a standardised target.

    Returns:
        Pipeline: the full estimator (settings in MLP_FIXED, alpha tuned with MLP_GRID).
    """
    network = TransformedTargetRegressor(regressor=QuietMLPRegressor(**MLP_FIXED), transformer=StandardScaler())
    return _pipeline(network, scale=True)


def regression_specs(target: str) -> list[ModelSpec]:
    """All regression models of the benchmark for `target` ('ref_mean' or 'ref_cv').

    Baselines (population mean, direct, calibrated direct), then ridge and LightGBM
    on 'cgm' and 'cgm+covariates', and random forest and a small neural network (MLP)
    on 'cgm' only (the slowest models).

    Returns:
        list[ModelSpec]: the models to evaluate.
    """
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
    specs.append(ModelSpec("mlp", "cgm", mlp_pipeline(), _prefixed(MLP_GRID, "model__regressor__")))
    return specs


def classification_specs() -> list[ModelSpec]:
    """All classifiers of the secondary high_cv task.

    Training prevalence, direct CV score, calibrated direct (logistic regression on
    the input CV), then logistic regression and LightGBM on 'cgm' and
    'cgm+covariates', and random forest on 'cgm'.

    Returns:
        list[ModelSpec]: the classifiers to evaluate.
    """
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
    """Participant table of window (k, gap): CGM features, covariates and targets.

    Reads the cached features (features.load_features), the covariates
    (data.load_participants) and the targets (features.load_targets), all written by
    scripts/01_prepare_data.py. CGM columns that are entirely missing for this
    window (e.g. modd for k = 1) are dropped.

    Returns:
        tuple: (table indexed by user_id, list of usable CGM feature columns).
    """
    feats = load_features(k, gap).set_index("user_id")
    cgm_cols = [c for c in feats.columns if feats[c].notna().any()]
    participants = load_participants().set_index("user_id")
    covariates = participants[COVARIATES]
    targets = load_targets().set_index("user_id")
    table = feats[cgm_cols].join(covariates, how="left").join(targets, how="inner")
    return table.sort_index(), cgm_cols


def feature_columns(feature_set: str, target: str, cgm_cols: list[str]) -> list[str]:
    """Input columns of a feature set for `target`.

    'none' still passes one column (the dummy models ignore it); 'single' is the
    input statistic matching the target.

    Returns:
        list[str]: column names.

    Raises:
        ValueError: for an unknown feature set.
    """
    if feature_set in ("none", "single"):
        return [DIRECT_FEATURE[target]]
    if feature_set == "cgm":
        return list(cgm_cols)
    if feature_set == "cgm+covariates":
        return list(cgm_cols) + COVARIATES
    raise ValueError(f"unknown feature set {feature_set!r}")


def high_cv_labels(train_cv: pd.Series, test_cv: pd.Series) -> tuple[float, np.ndarray, np.ndarray]:
    """Labels of the high_cv task: ref_cv at or above the 75th percentile of the training participants.

    The cutoff is computed on the training participants only, then applied to both
    sets, so the test fold does not influence it.

    Returns:
        tuple: (cutoff, training labels, test labels).
    """
    cutoff = float(train_cv.quantile(HIGH_CV_QUANTILE))
    return cutoff, (train_cv >= cutoff).to_numpy(int), (test_cv >= cutoff).to_numpy(int)


# --------------------------------------------------------------------------- fitting

def fit_select(spec: ModelSpec, X: pd.DataFrame, y, cv: list, scoring: str) -> tuple[BaseEstimator, dict, float]:
    """Tune a model by inner CV over its grid and refit it on all of X.

    Models without a grid are still cross-validated on the same inner folds, so
    every model of a split has a comparable inner score. The direct score classifier
    has no probabilities, so its log-loss score is NaN.

    Parameters:
        spec (ModelSpec): model, feature set and grid.
        X, y: outer-training features and target.
        cv (list): inner folds (from inner_folds).
        scoring (str): sklearn scoring (higher is better).

    Returns:
        tuple: (fitted model, selected hyper-parameters, best inner score).
    """
    if scoring == CLASSIFICATION_SCORING and not hasattr(spec.estimator, "predict_proba"):
        return clone(spec.estimator).fit(X, y), {}, np.nan
    search = GridSearchCV(clone(spec.estimator), spec.grid or {}, scoring=scoring, cv=cv, n_jobs=1, refit=True,
                          error_score="raise")
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def _clean_params(params: dict) -> str:
    """Selected hyper-parameters as a JSON string, with the pipeline prefixes removed."""
    out = {}
    for name, value in params.items():
        short = name.removeprefix("model__").removeprefix("regressor__")
        out[short] = value.item() if isinstance(value, np.generic) else value
    return json.dumps(out, sort_keys=True)


def classifier_scores(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """Probability of the positive class, or the decision score for non-probabilistic models."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def youden_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Score threshold that maximises Youden's J (sensitivity + specificity - 1).

    Ties go to the highest threshold.
    """
    fpr, tpr, thresholds = roc_curve(y, score)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def training_threshold(model: BaseEstimator, X: pd.DataFrame, y: np.ndarray, cv: list) -> float:
    """Threshold for hard labels, chosen on training data only.

    Uses inner-CV out-of-fold scores of the selected model, so the threshold of
    flexible models is not chosen on over-fitted training scores.

    Returns:
        float: the threshold.
    """
    method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
    oof = cross_val_predict(clone(model), X, y, cv=cv, method=method)
    return youden_threshold(y, oof[:, 1] if oof.ndim == 2 else oof)


def regression_importance(model: BaseEstimator, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Permutation importance on the outer test fold: increase in MAE when one feature is shuffled.

    Returns:
        DataFrame: feature, importance (mean over repeats) and importance_sd.
    """
    result = permutation_importance(model, X, y, scoring=REGRESSION_SCORING, n_repeats=N_PERMUTATION_REPEATS,
                                    random_state=SEED, n_jobs=1)
    return pd.DataFrame({"feature": X.columns, "importance": result.importances_mean,
                         "importance_sd": result.importances_std})


def ridge_coefficients(model: Pipeline, columns: list[str]) -> pd.DataFrame:
    """Ridge coefficients per SD of each feature, in target units.

    Features are standardised, so coefficients are comparable. With log_target, the
    coefficients are in log units and are converted approximately by multiplying by
    exp(intercept); the raw values are kept too.

    Returns:
        DataFrame: feature, coefficient, coefficient_raw and log_target.
    """
    wrapper = model.named_steps["model"]
    raw = wrapper.regressor_.coef_
    scale = np.exp(wrapper.regressor_.intercept_) if wrapper.log_target else 1.0
    return pd.DataFrame({"feature": columns, "coefficient": raw * scale, "coefficient_raw": raw,
                         "log_target": wrapper.log_target})


# --------------------------------------------------------------------------- one outer split

@dataclass
class SplitResult:
    """Tables produced by one outer split; run_benchmark concatenates them over all splits."""

    regression: list = field(default_factory=list)
    classification: list = field(default_factory=list)
    hparams: list = field(default_factory=list)
    importance: list = field(default_factory=list)
    coefficients: list = field(default_factory=list)


def inner_folds(n: int, y_strata: np.ndarray | None = None) -> list:
    """Inner CV folds over the outer-training participants, with a fixed seed.

    Stratified on the labels for classification. The same folds are used by every
    model of a split.

    Parameters:
        n (int): number of outer-training participants.
        y_strata (ndarray, optional): labels to stratify on.

    Returns:
        list: (train_index, validation_index) pairs.
    """
    if y_strata is None:
        return list(KFold(N_INNER_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(n)))
    return list(StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(n), y_strata))


def _hparam_row(task: str, target: str, spec: ModelSpec, keys: dict, params: dict, score: float,
                seconds: float) -> dict:
    """One row of the hyper-parameter table: selected parameters, inner score and fit time."""
    return {"task": task, "target": target, "model": spec.name, "feature_set": spec.feature_set, **keys,
            "params": _clean_params(params), "inner_score": score, "fit_seconds": seconds}


SpecsFn = Callable[[str], list[ModelSpec]]


def _run_regression(train, test, cgm_cols, keys, with_importance, specs_fn: SpecsFn, out: SplitResult) -> None:
    """Fit and evaluate every regression model of one outer split, for both targets.

    Stores the test predictions and the selected hyper-parameters in `out`, plus the
    permutation importances and ridge coefficients if `with_importance`.
    """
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
    """Fit and evaluate every classifier of the high_cv task on one outer split.

    The high-CV cutoff and the label threshold are chosen on the training
    participants only. Results are stored in `out`.
    """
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
    """Fit every model on the training participants of one outer split and predict its test fold.

    Parameters:
        table (DataFrame): output of load_window for window (k, gap).
        cgm_cols (list[str]): usable CGM feature columns.
        k, gap (int): input window.
        repeat, fold (int): outer split.
        test_ids (ndarray): participants of the test fold.
        with_importance (bool): also compute importances and coefficients.
        specs_fn (callable): target -> list of regression models (default: full benchmark).
        with_classification (bool): also run the high_cv classifiers.

    Returns:
        SplitResult: predictions and diagnostics of this split.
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
    """The frozen outer splits (data/processed/splits.parquet) as (repeat, fold, test user_ids).

    Parameters:
        repeats (list[int], optional): keep only these repeats.
    """
    splits = load_splits()
    if repeats is not None:
        splits = splits[splits["repeat"].isin(repeats)]
    return [(int(r), int(f), grp["user_id"].to_numpy())
            for (r, f), grp in splits.groupby(["repeat", "fold"], sort=True)]


REGRESSION_COLUMNS = ["user_id", "target", "model", "feature_set", "k", "gap", "repeat", "fold", "y_true", "y_pred"]
CLASSIFICATION_COLUMNS = ["user_id", "target", "model", "feature_set", "k", "gap", "repeat", "fold", "cutoff",
                          "y_true", "y_prob", "y_pred", "is_probability", "threshold"]


def _concat(frames: list, columns: list[str] | None = None) -> pd.DataFrame:
    """Concatenate a list of tables (an empty table with `columns` if the list is empty)."""
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    return df[columns] if columns else df


def run_benchmark(windows: list[tuple[int, int]], repeats: list[int] | None = None, n_jobs: int = -1,
                  verbose: int = 5, specs_fn: SpecsFn = regression_specs, with_classification: bool = True,
                  with_importance: bool = True) -> dict[str, pd.DataFrame]:
    """Run all models on every window and outer split, in parallel (one task per window x split).

    Importances are only computed for IMPORTANCE_WINDOWS. The caller
    (scripts/04_train_models.py) saves the returned tables.

    Parameters:
        windows (list[tuple[int, int]]): (k, gap) windows to evaluate.
        repeats (list[int], optional): outer repeats to use (default: all).
        n_jobs (int): number of parallel processes (-1 = all cores).
        verbose (int): joblib verbosity.
        specs_fn (callable): target -> list of regression models.
        with_classification (bool): also run the high_cv task.
        with_importance (bool): compute importances and ridge coefficients.

    Returns:
        dict: long tables 'regression', 'classification' (out-of-fold predictions),
        'hparams', 'importance' and 'coefficients'.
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
    """Set the column types of the output tables, as expected by the evaluation code."""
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
    """MAE, RMSE, bias and R^2 of the predictions of one test fold."""
    err = df["y_pred"] - df["y_true"]
    return pd.Series({"mae": mean_absolute_error(df["y_true"], df["y_pred"]),
                      "rmse": root_mean_squared_error(df["y_true"], df["y_pred"]),
                      "bias": err.mean(),
                      "r2": r2_score(df["y_true"], df["y_pred"])})


def _classification_fold_metrics(df: pd.DataFrame) -> pd.Series:
    """ROC-AUC, PR-AUC, Brier score, balanced accuracy, sensitivity and specificity of one test fold."""
    y, score, pred = df["y_true"], df["y_prob"], df["y_pred"]
    is_prob = bool(df["is_probability"].iloc[0])
    return pd.Series({"roc_auc": roc_auc_score(y, score),
                      "pr_auc": average_precision_score(y, score),
                      "brier": brier_score_loss(y, score) if is_prob else np.nan,
                      "balanced_accuracy": balanced_accuracy_score(y, pred),
                      "sensitivity": pred[y == 1].mean(),
                      "specificity": 1 - pred[y == 0].mean()})


def fold_metrics(predictions: pd.DataFrame, task: str) -> pd.DataFrame:
    """Test-fold metrics: one row per (target, model, feature_set, k, gap, repeat, fold).

    Parameters:
        predictions (DataFrame): output table of run_benchmark.
        task (str): "regression" or "classification".
    """
    func = _regression_fold_metrics if task == "regression" else _classification_fold_metrics
    return predictions.groupby(FOLD_KEYS, sort=True).apply(func, include_groups=False).reset_index()


def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD of each metric over the outer test folds, per target, method and window.

    Returns:
        DataFrame: <metric>_mean, <metric>_std and n_folds.
    """
    metrics = [c for c in per_fold.columns if c not in FOLD_KEYS]
    agg = per_fold.groupby(GROUP_KEYS, sort=True)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    n = per_fold.groupby(GROUP_KEYS, sort=True).size().rename("n_folds")
    return agg.join(n).reset_index()


def summarise_by_feature(per_split: pd.DataFrame, value: str) -> pd.DataFrame:
    """Mean and SD over splits of a per-feature quantity (importance or coefficient), with a rank.

    Rank 1 = largest mean absolute value within (target, model, feature_set, window).

    Parameters:
        per_split (DataFrame): importance or coefficients table of run_benchmark.
        value (str): column to summarise.
    """
    agg = (per_split.groupby(GROUP_KEYS + ["feature"], sort=True)[value]
           .agg(["mean", "std", "count"]).add_prefix(f"{value}_").reset_index())
    agg["rank"] = (agg[f"{value}_mean"].abs().groupby([agg[c] for c in GROUP_KEYS])
                   .rank(ascending=False, method="first").astype(int))
    return agg.sort_values(GROUP_KEYS + ["rank"]).reset_index(drop=True)


def compare_to_reference(per_fold: pd.DataFrame, reference: tuple[str, str] = ("ridge", "cgm"),
                         metric: str = "mae") -> pd.DataFrame:
    """Compare each model with a reference model (default ridge on 'cgm'), fold by fold.

    Parameters:
        per_fold (DataFrame): output of models.fold_metrics.
        reference (tuple[str, str]): (model, feature_set) of the reference.
        metric (str): metric to compare (default MAE).

    Returns:
        DataFrame: one row per (target, model, feature_set, k, gap) with the mean metric
        of the model and of the reference, the mean and SD of the per-fold difference
        (model - reference; < 0 = model better) and the share of folds where the
        model is better.
    """
    ref_name, ref_fs = reference
    keys = [c for c in FOLD_KEYS if c not in ("model", "feature_set")]
    ref = per_fold[(per_fold["model"] == ref_name) & (per_fold["feature_set"] == ref_fs)]
    ref = ref[keys + [metric]].rename(columns={metric: f"{metric}_reference"})
    paired = per_fold.merge(ref, on=keys)
    paired = paired[~((paired["model"] == ref_name) & (paired["feature_set"] == ref_fs))]
    paired["diff"] = paired[metric] - paired[f"{metric}_reference"]
    group = ["target", "model", "feature_set", "k", "gap"]
    out = paired.groupby(group).agg(**{
        metric: (metric, "mean"),
        f"{metric}_reference": (f"{metric}_reference", "mean"),
        "diff_mean": ("diff", "mean"),
        "diff_sd": ("diff", "std"),
        "frac_folds_better": ("diff", lambda d: float((d < 0).mean())),
        "n_folds": ("diff", "size"),
    })
    out = out.reset_index()
    out.insert(2, "reference", f"{ref_name} ({ref_fs})")
    return out
