"""LOO Ensemble Predictors para generar residuos sin data leakage."""

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


class LOOEnsemblePredictor:
    """Leave-One-Out Ensemble Predictor.

    Generates B bootstrap models and computes LOO predictions
    to obtain residuals without data leakage, as described in the SPCI paper.

    Args:
        base_model_class: Sklearn-compatible regressor class.
        base_model_params: Parameters for the base model.
        n_bootstraps: Number of bootstrap samples (B).
        random_state: Random seed for reproducibility.
    """

    def __init__(
        self,
        base_model_class: type = GradientBoostingRegressor,
        base_model_params: dict | None = None,
        n_bootstraps: int = 25,
        random_state: int = 42,
    ) -> None:
        self.base_model_class = base_model_class
        self.base_model_params = base_model_params or {}
        self.n_bootstraps = n_bootstraps
        self.random_state = random_state
        self.models: list = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LOOEnsemblePredictor":
        """Fit B bootstrap models.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target array of shape (n_samples,).

        Returns:
            Self.
        """
        n = X.shape[0]
        rng = np.random.RandomState(self.random_state)
        self.models = []
        self.bootstrap_indices_: list[set] = []

        for _ in range(self.n_bootstraps):
            indices = rng.choice(n, size=n, replace=True)
            model = self.base_model_class(**self.base_model_params)
            model.fit(X[indices], y[indices])
            self.models.append(model)
            self.bootstrap_indices_.append(set(indices.tolist()))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using ensemble average of all B models.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of predictions of shape (n_samples,).
        """
        predictions = np.array([model.predict(X) for model in self.models])
        return np.mean(predictions, axis=0)

    def predict_loo(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute LOO residuals for training data.

        For each sample i, average predictions only from models
        whose bootstrap sample did NOT include i.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target array of shape (n_samples,).

        Returns:
            Array of LOO residuals of shape (n_samples,).
        """
        n = X.shape[0]
        # Pre-compute all model predictions
        all_preds = np.array([model.predict(X) for model in self.models])
        # Fallback: ensemble average for samples with no OOB models
        ensemble_mean = np.mean(all_preds, axis=0)

        y_hat_loo = np.empty(n)
        for i in range(n):
            oob_mask = [
                b for b in range(self.n_bootstraps)
                if i not in self.bootstrap_indices_[b]
            ]
            if oob_mask:
                y_hat_loo[i] = np.mean(all_preds[oob_mask, i])
            else:
                y_hat_loo[i] = ensemble_mean[i]

        return y - y_hat_loo
