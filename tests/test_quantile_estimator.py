"""Tests para QuantileEstimator."""

import numpy as np
import pytest

from src.quantile_estimator import QuantileEstimator


@pytest.fixture
def synthetic_data():
    """Generate simple synthetic data for testing."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 3)
    y = X[:, 0] + 0.5 * rng.randn(100)
    return X, y


@pytest.fixture
def fitted_estimator(synthetic_data):
    """Return a fitted QuantileEstimator."""
    X, y = synthetic_data
    est = QuantileEstimator(n_estimators=20, random_state=42)
    est.fit(X, y)
    return est


class TestFit:
    def test_fit_returns_self(self, synthetic_data):
        X, y = synthetic_data
        est = QuantileEstimator(n_estimators=10, random_state=42)
        result = est.fit(X, y)
        assert result is est

    def test_fit_marks_fitted(self, synthetic_data):
        X, y = synthetic_data
        est = QuantileEstimator(n_estimators=10, random_state=42)
        assert not est._is_fitted
        est.fit(X, y)
        assert est._is_fitted

    def test_fit_rejects_1d_X(self, synthetic_data):
        _, y = synthetic_data
        est = QuantileEstimator()
        with pytest.raises(ValueError, match="X must be 2D"):
            est.fit(np.ones(100), y)

    def test_fit_rejects_mismatched_samples(self, synthetic_data):
        X, _ = synthetic_data
        est = QuantileEstimator()
        with pytest.raises(ValueError, match="same number of samples"):
            est.fit(X, np.ones(50))


class TestPredict:
    def test_predict_before_fit_raises(self):
        est = QuantileEstimator()
        with pytest.raises(RuntimeError, match="not fitted"):
            est.predict(np.ones((5, 3)), quantiles=[0.5])

    def test_predict_shape(self, fitted_estimator, synthetic_data):
        X, _ = synthetic_data
        quantiles = [0.1, 0.5, 0.9]
        result = fitted_estimator.predict(X[:10], quantiles=quantiles)
        assert result.shape == (10, 3)

    def test_quantile_ordering(self, fitted_estimator, synthetic_data):
        X, _ = synthetic_data
        result = fitted_estimator.predict(X, quantiles=[0.05, 0.5, 0.95])
        # q_low <= q_median <= q_high for all samples
        assert np.all(result[:, 0] <= result[:, 1])
        assert np.all(result[:, 1] <= result[:, 2])

    def test_predict_with_ndarray_quantiles(self, fitted_estimator, synthetic_data):
        X, _ = synthetic_data
        quantiles = np.array([0.25, 0.75])
        result = fitted_estimator.predict(X[:5], quantiles=quantiles)
        assert result.shape == (5, 2)
