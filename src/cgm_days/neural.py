"""Small MLPs added to the regression benchmark (run by scripts/06_neural_network.py)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .models import (DIRECT_FEATURE, FOLD_KEYS, ModelSpec, _pipeline, _prefixed, regression_specs)
from . import config as C

# Fixed (non-tuned) settings.
MLP_FIXED = {
    "solver": "adam",
    "learning_rate_init": 1e-3,
    "early_stopping": True,      # stop when the internal hold-out score stops improving
    "validation_fraction": 0.15,  # share of the training participants held out for early stopping
    "n_iter_no_change": 20,
    "max_iter": 2000,
    "random_state": C.RANDOM_SEED,
}
# Searched by the inner CV: network size and weight decay (L2 penalty).
MLP_GRID = {"hidden_layer_sizes": [(16,), (32, 16)], "alpha": [1e-3, 1e-2, 1e-1, 1.0]}

# Models the networks are compared with (same splits, same inner folds).
REFERENCE_MODELS = {("direct", "single"), ("calibrated_direct", "single"), ("ridge", "cgm")}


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


class ResidualRegressor(RegressorMixin, BaseEstimator):
    """Fit `regressor` on y - X[base_feature], then add X[base_feature] back when predicting.

    base_feature is the direct estimate ('mean' or 'cv'). The model starts from the
    direct estimate and only learns a correction; if it learns nothing useful, it
    falls back to the direct estimate. X must be a DataFrame.
    """

    def __init__(self, regressor=None, base_feature: str = "mean"):
        self.regressor = regressor
        self.base_feature = base_feature

    def _base(self, X) -> np.ndarray:
        """Values of the base feature column of X (raises TypeError if X is not a DataFrame)."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ResidualRegressor needs a DataFrame to find the base feature column")
        return X[self.base_feature].to_numpy(float)

    def fit(self, X, y):
        """Fit a copy of `regressor` on the residual y - base."""
        y = np.asarray(y, dtype=float)
        self.regressor_ = clone(self.regressor).fit(X, y - self._base(X))
        self.n_features_in_ = np.shape(X)[1]
        return self

    def predict(self, X):
        """Prediction = base feature + predicted residual."""
        return self._base(X) + self.regressor_.predict(X)


def mlp_pipeline() -> BaseEstimator:
    """Median imputation, standardised inputs and an MLP trained on a standardised target.

    Settings that are not tuned are in MLP_FIXED (adam, early stopping on 15% of the
    training participants, fixed seed).

    Returns:
        Pipeline: the full estimator.
    """
    network = TransformedTargetRegressor(regressor=QuietMLPRegressor(**MLP_FIXED), transformer=StandardScaler())
    return _pipeline(network, scale=True)


def mlp_specs(target: str) -> list[ModelSpec]:
    """Models of the neural-network experiment for `target`.

    The reference models (direct, calibrated direct, ridge on 'cgm') and the two
    MLPs, with the grid MLP_GRID (network size and weight decay alpha). Passed to
    models.run_benchmark as specs_fn.

    Returns:
        list[ModelSpec]: the models to evaluate.
    """
    reference = [s for s in regression_specs(target) if (s.name, s.feature_set) in REFERENCE_MODELS]
    grid = _prefixed(MLP_GRID, "model__regressor__")
    return reference + [
        ModelSpec("mlp", "cgm", mlp_pipeline(), grid),
        ModelSpec("mlp_residual", "cgm", ResidualRegressor(mlp_pipeline(), DIRECT_FEATURE[target]),
                  _prefixed(grid, "regressor__")),
    ]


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