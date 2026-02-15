"""Utilidades generales para el proyecto SPCI."""

import random

import numpy as np


def set_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)


def pinball_loss(residuals: np.ndarray, alpha: float) -> float:
    """Compute the pinball (quantile) loss.

    Args:
        residuals: Array of residuals (y_true - y_pred).
        alpha: Quantile level in (0, 1).

    Returns:
        Mean pinball loss.
    """
    return np.mean(
        np.where(
            residuals >= 0,
            alpha * residuals,
            (alpha - 1) * residuals,
        )
    )
