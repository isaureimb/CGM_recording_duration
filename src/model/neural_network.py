from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def make_mlp(seed=42):
    """
    Small, strongly regularized multilayer perceptron (MLP) for tabular CGM features.

    Args:
        seed (int): random seed for the weight initialization and the internal
            validation split, so results are reproducible.

    Returns:
        TransformedTargetRegressor: an untrained model with fit / predict methods,
            usable like any other scikit-learn model.
    """
    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16),   # small network
        alpha=1e-2,                    # weight decay (L2 penalty)
        learning_rate_init=1e-3,
        early_stopping=True,           # stops when the internal validation score stops improving
        validation_fraction=0.15,
        n_iter_no_change=20,
        max_iter=2000,
        random_state=seed,
    )
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), mlp)
    return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())