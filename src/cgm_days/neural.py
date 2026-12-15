"""Small multilayer perceptrons (MLP) added to the regression benchmark.

Two networks, both on the 'cgm' feature set and tuned by the same inner CV as the
other models (`models.fit_select`):

- 'mlp':          predicts the reference target directly.
- 'mlp_residual': predicts the correction to the direct estimate
                  (target - input mean, or target - input CV) and adds it back.
                  It starts from the best simple method and only has to learn what
                  improves it, which suits a small sample.

Both are kept small and strongly regularised (few hundred training participants):
weight decay (`alpha`), early stopping on an internal 15 % hold-out of the
training participants, and standardised inputs and targets. All preprocessing
lives inside the pipeline, so it is fitted on training folds only.
"""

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
    """MLPRegressor that does not flood the log with convergence warnings.

    Early stopping usually ends training before max_iter; the remaining warnings
    (thousands across the benchmark) carry no information here.
    """

    def fit(self, X, y):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return super().fit(X, y)


class ResidualRegressor(RegressorMixin, BaseEstimator):
    """Fit `regressor` on (y - X[base_feature]) and add X[base_feature] back at prediction time.

    `base_feature` is the direct estimate ('mean' or 'cv'); X must be a DataFrame.
    If the regressor learns nothing useful, the prediction falls back to the direct estimate.
    """

    def __init__(self, regressor=None, base_feature: str = "mean"):
        self.regressor = regressor
        self.base_feature = base_feature

    def _base(self, X) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ResidualRegressor needs a DataFrame to find the base feature column")
        return X[self.base_feature].to_numpy(float)

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.regressor_ = clone(self.regressor).fit(X, y - self._base(X))
        self.n_features_in_ = np.shape(X)[1]
        return self

    def predict(self, X):
        return self._base(X) + self.regressor_.predict(X)


def mlp_pipeline() -> BaseEstimator:
    """Median imputation + standardised inputs + MLP on a standardised target."""
    network = TransformedTargetRegressor(regressor=QuietMLPRegressor(**MLP_FIXED), transformer=StandardScaler())
    return _pipeline(network, scale=True)


def mlp_specs(target: str) -> list[ModelSpec]:
    """Reference models (direct, calibrated direct, ridge on cgm) + the two MLPs, for `target`."""
    reference = [s for s in regression_specs(target) if (s.name, s.feature_set) in REFERENCE_MODELS]
    grid = _prefixed(MLP_GRID, "model__regressor__")
    return reference + [
        ModelSpec("mlp", "cgm", mlp_pipeline(), grid),
        ModelSpec("mlp_residual", "cgm", ResidualRegressor(mlp_pipeline(), DIRECT_FEATURE[target]),
                  _prefixed(grid, "regressor__")),
    ]


def compare_to_reference(per_fold: pd.DataFrame, reference: tuple[str, str] = ("ridge", "cgm"),
                         metric: str = "mae") -> pd.DataFrame:
    """Each model vs the reference model, paired over the same outer test folds.

    One row per (target, model, feature_set, k, gap): mean metric of the model and of
    the reference, mean and SD of the per-fold difference (model - reference; < 0 =
    model better), and the share of folds where the model is better.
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
