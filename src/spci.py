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
        # 1. Entrenar ensemble
        self.predictor.fit(X_train, Y_train)

        # 2. Calcular residuos LOO
        loo_residuals = self.predictor.predict_loo(X_train, Y_train)

        # 3. Construir features de ventana deslizante para QRF
        w = self.window_size
        n = len(loo_residuals)
        X_tilde = np.array([
            loo_residuals[i : i + w] for i in range(n - w)
        ])  # shape: (n - w, w)
        Y_tilde = loo_residuals[w:]  # shape: (n - w,)

        # 4. Entrenar QRF
        self.quantile_estimator.fit(X_tilde, Y_tilde)

        # 5. Guardar últimos w residuos para el test loop
        self.residuals = loo_residuals[-w:].tolist()

        return self

    def predict_interval(self, X_t: np.ndarray) -> tuple[float, float, float]:
        """Predict a confidence interval for a single time step.

        Uses the recent residual window to estimate quantiles
        and constructs the prediction interval. Optimizes beta
        to find the narrowest interval at the target coverage level.

        Args:
            X_t: Feature vector for time t, shape (1, n_features).

        Returns:
            Tuple of (y_pred, lower_bound, upper_bound).
        """
        # 1. Predicción puntual
        y_pred = self.predictor.predict(X_t)[0]

        # 2. Feature de residuos recientes
        w = self.window_size
        x_tilde = np.array(self.residuals[-w:]).reshape(1, w)

        # 3. Optimizar β ∈ [0, α] via grid search
        n_grid = 100
        eps = 1e-6
        betas = np.linspace(0, self.alpha, n_grid)
        # Todos los niveles de cuantil necesarios (lower y upper para cada β)
        lower_quantiles = np.clip(betas, eps, 1 - eps)
        upper_quantiles = np.clip(1 - self.alpha + betas, eps, 1 - eps)
        all_quantiles = np.concatenate([lower_quantiles, upper_quantiles])

        # Una sola llamada batched al QRF
        all_predictions = self.quantile_estimator.predict(
            x_tilde, all_quantiles.tolist()
        )
        # shape: (1, 2*n_grid) → flatten
        all_predictions = all_predictions.flatten()
        q_lows = all_predictions[:n_grid]
        q_highs = all_predictions[n_grid:]

        # Elegir β que minimiza el ancho del intervalo
        widths = q_highs - q_lows
        best_idx = np.argmin(widths)
        q_low = q_lows[best_idx]
        q_high = q_highs[best_idx]

        # 4. Intervalo: ŷ + cuantiles del residuo
        lower_bound = y_pred + q_low
        upper_bound = y_pred + q_high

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
