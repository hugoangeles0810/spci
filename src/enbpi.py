"""EnbPI - Ensemble Batch Prediction Intervals (Xu & Xie, 2021).

Baseline method that uses empirical quantiles of absolute residuals
to construct symmetric prediction intervals. Predecessor of SPCI.
"""

import numpy as np

from src.ensemble import LOOEnsemblePredictor


class EnbPI:
    """Ensemble Batch Prediction Intervals.

    Constructs symmetric prediction intervals using empirical quantiles
    of recent absolute residuals. Unlike SPCI, it does not use QRF
    for adaptive interval estimation.

    Args:
        alpha: Miscoverage level (e.g. 0.1 for 90% coverage).
        window_size: Number of recent residuals (w) used for quantile.
        predictor: LOOEnsemblePredictor instance for point predictions.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        window_size: int = 20,
        predictor: LOOEnsemblePredictor | None = None,
    ) -> None:
        self.alpha = alpha
        self.window_size = window_size
        self.predictor = predictor or LOOEnsemblePredictor()
        self.residuals: list[float] = []

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> "EnbPI":
        """Fit the predictor and compute initial residuals.

        1. Fit the ensemble predictor on (X_train, Y_train).
        2. Compute LOO residuals on training data.
        3. Keep last w residuals for the test loop.

        Args:
            X_train: Training features of shape (n_train, n_features).
            Y_train: Training targets of shape (n_train,).

        Returns:
            Self.
        """
        # 1. Entrenar ensemble
        self.predictor.fit(X_train, Y_train)

        # 2. Calcular residuos LOO
        loo_residuals = self.predictor.predict_loo(X_train, Y_train)

        # 3. Guardar últimos w residuos para el test loop
        w = self.window_size
        self.residuals = loo_residuals[-w:].tolist()

        return self

    def predict_interval(self, X_t: np.ndarray) -> tuple[float, float, float]:
        """Predict a symmetric confidence interval for a single time step.

        Uses the empirical quantile of recent absolute residuals to
        construct a symmetric interval around the point prediction.

        Args:
            X_t: Feature vector for time t, shape (1, n_features).

        Returns:
            Tuple of (y_pred, lower_bound, upper_bound).
        """
        # 1. Predicción puntual
        y_pred = self.predictor.predict(X_t)[0]

        # 2. Cuantil empírico de |residuos| recientes
        w = self.window_size
        recent = np.abs(self.residuals[-w:])
        q = np.quantile(recent, 1 - self.alpha)

        # 3. Intervalo simétrico
        lower_bound = y_pred - q
        upper_bound = y_pred + q

        return float(y_pred), float(lower_bound), float(upper_bound)

    def update(self, Y_t: float, Y_pred: float) -> None:
        """Update the residual history after observing the true value.

        Args:
            Y_t: True observed value at time t.
            Y_pred: Predicted value at time t.
        """
        residual = Y_t - Y_pred
        self.residuals.append(residual)

    def run(
        self, X_test: np.ndarray, Y_test: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run EnbPI sequentially over the test set.

        For each test point t:
            1. Predict interval using current residual window.
            2. Observe Y_t and update residuals.

        Args:
            X_test: Test features of shape (n_test, n_features).
            Y_test: Test targets of shape (n_test,).

        Returns:
            Tuple of (Y_pred, lower_bounds, upper_bounds) arrays.
        """
        n_test = X_test.shape[0]
        predictions = np.empty(n_test)
        lower_bounds = np.empty(n_test)
        upper_bounds = np.empty(n_test)

        for t in range(n_test):
            X_t = X_test[t : t + 1]
            y_pred, lower, upper = self.predict_interval(X_t)
            predictions[t] = y_pred
            lower_bounds[t] = lower
            upper_bounds[t] = upper
            self.update(Y_test[t], y_pred)

        return predictions, lower_bounds, upper_bounds
