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
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using ensemble average of all B models.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of predictions of shape (n_samples,).
        """
        raise NotImplementedError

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
        raise NotImplementedError
