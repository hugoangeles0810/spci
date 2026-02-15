"""Tests para src/utils.py."""

import numpy as np

from src.utils import pinball_loss, set_seeds


class TestSetSeeds:
    def test_reproducibility(self):
        """Verify that set_seeds produces reproducible random numbers."""
        set_seeds(123)
        a = np.random.rand(5)
        set_seeds(123)
        b = np.random.rand(5)
        np.testing.assert_array_equal(a, b)

    def test_different_seeds_differ(self):
        """Verify that different seeds produce different numbers."""
        set_seeds(1)
        a = np.random.rand(5)
        set_seeds(2)
        b = np.random.rand(5)
        assert not np.array_equal(a, b)


class TestPinballLoss:
    def test_zero_residuals(self):
        """Pinball loss should be zero when residuals are zero."""
        residuals = np.zeros(10)
        assert pinball_loss(residuals, 0.1) == 0.0

    def test_positive_residuals(self):
        """For positive residuals, loss = alpha * residual."""
        residuals = np.array([1.0, 2.0, 3.0])
        alpha = 0.1
        expected = np.mean(alpha * residuals)
        assert np.isclose(pinball_loss(residuals, alpha), expected)

    def test_negative_residuals(self):
        """For negative residuals, loss = (alpha - 1) * residual."""
        residuals = np.array([-1.0, -2.0, -3.0])
        alpha = 0.1
        expected = np.mean((alpha - 1) * residuals)
        assert np.isclose(pinball_loss(residuals, alpha), expected)

    def test_symmetric_at_half(self):
        """At alpha=0.5, pinball loss is symmetric."""
        r_pos = np.array([1.0])
        r_neg = np.array([-1.0])
        assert np.isclose(pinball_loss(r_pos, 0.5), pinball_loss(r_neg, 0.5))
