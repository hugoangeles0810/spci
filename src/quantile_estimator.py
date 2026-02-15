"""Wrapper para Quantile Regression Forest (QRF)."""

import numpy as np
from quantile_forest import RandomForestQuantileRegressor


class QuantileEstimator:
    """Quantile estimator based on Quantile Regression Forest.

    Wraps RandomForestQuantileRegressor to estimate conditional quantiles
    of the residual distribution, used in SPCI for adaptive interval width.

    Args:
        n_estimators: Number of trees in the forest.
        min_samples_leaf: Minimum samples per leaf node.
        random_state: Random seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        min_samples_leaf: int = 5,
        random_state: int = 42,
    ) -> None:
        self.model = RandomForestQuantileRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantileEstimator":
        """Fit the quantile regression forest.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target array of shape (n_samples,).

        Returns:
            Self.
        """
        raise NotImplementedError

    def predict(
        self, X: np.ndarray, quantiles: list[float] | np.ndarray
    ) -> np.ndarray:
        """Predict conditional quantiles.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            quantiles: List of quantile levels to predict, e.g. [0.05, 0.95].

        Returns:
            Array of shape (n_samples, len(quantiles)) with predicted quantiles.
        """
        raise NotImplementedError
