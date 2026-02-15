"""SPCI - Sequential Predictive Conformal Inference (Algorithm 1)."""

import numpy as np

from src.ensemble import LOOEnsemblePredictor
from src.quantile_estimator import QuantileEstimator


class SPCI:
    """Sequential Predictive Conformal Inference.

    Implements Algorithm 1 from Chen Xu & Yao Xie (ICML 2023).
    Produces distribution-free prediction intervals for time series
    by exploiting temporal dependence among prediction residuals
    via quantile regression.

    Args:
        alpha: Miscoverage level (e.g. 0.1 for 90% coverage).
        window_size: Number of recent residuals (w) used as features
            for the quantile estimator.
        quantile_estimator: QuantileEstimator instance for adaptive intervals.
        predictor: LOOEnsemblePredictor instance for point predictions.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        window_size: int = 20,
        quantile_estimator: QuantileEstimator | None = None,
        predictor: LOOEnsemblePredictor | None = None,
    ) -> None:
        self.alpha = alpha
        self.window_size = window_size
        self.quantile_estimator = quantile_estimator or QuantileEstimator()
        self.predictor = predictor or LOOEnsemblePredictor()
        self.residuals: list[float] = []

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> "SPCI":
        """Fit the predictor and quantile estimator on training data.

        1. Fit the ensemble predictor on (X_train, Y_train).
        2. Compute LOO residuals on training data.
        3. Build residual features (sliding windows) and fit QRF.

        Args:
            X_train: Training features of shape (n_train, n_features).
            Y_train: Training targets of shape (n_train,).

        Returns:
            Self.
        """
        raise NotImplementedError

    def predict_interval(self, X_t: np.ndarray) -> tuple[float, float, float]:
        """Predict a confidence interval for a single time step.

        Uses the recent residual window to estimate quantiles
        and constructs the prediction interval.

        Args:
            X_t: Feature vector for time t, shape (1, n_features).

        Returns:
            Tuple of (y_pred, lower_bound, upper_bound).
        """
        raise NotImplementedError

    def update(self, Y_t: float, Y_pred: float) -> None:
        """Update the residual history after observing the true value.

        Args:
            Y_t: True observed value at time t.
            Y_pred: Predicted value at time t.
        """
        raise NotImplementedError

    def run(
        self, X_test: np.ndarray, Y_test: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run SPCI sequentially over the test set.

        For each test point t:
            1. Predict interval using current residual window.
            2. Observe Y_t and update residuals.

        Args:
            X_test: Test features of shape (n_test, n_features).
            Y_test: Test targets of shape (n_test,).

        Returns:
            Tuple of (Y_pred, lower_bounds, upper_bounds) arrays.
        """
        raise NotImplementedError
