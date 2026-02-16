"""Métricas de evaluación para intervalos de predicción conformes."""

import matplotlib.pyplot as plt
import numpy as np


def coverage(Y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Compute empirical coverage of prediction intervals.

    Args:
        Y_true: True values of shape (n,).
        lower: Lower bounds of shape (n,).
        upper: Upper bounds of shape (n,).

    Returns:
        Fraction of Y_true values within [lower, upper].
    """
    return np.mean((Y_true >= lower) & (Y_true <= upper))


def average_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Compute average width of prediction intervals.

    Args:
        lower: Lower bounds of shape (n,).
        upper: Upper bounds of shape (n,).

    Returns:
        Mean interval width.
    """
    return np.mean(upper - lower)


def conditional_coverage(
    Y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute coverage per time segment (conditional coverage).

    Divides the test set into equal-sized bins and computes
    coverage for each bin to assess coverage uniformity.

    Args:
        Y_true: True values of shape (n,).
        lower: Lower bounds of shape (n,).
        upper: Upper bounds of shape (n,).
        n_bins: Number of time segments.

    Returns:
        Tuple of (bin_coverages, bin_edges).
    """
    n = len(Y_true)
    bin_edges = np.linspace(0, n, n_bins + 1, dtype=int)
    bin_coverages = np.empty(n_bins)

    for i in range(n_bins):
        start, end = bin_edges[i], bin_edges[i + 1]
        bin_coverages[i] = coverage(Y_true[start:end], lower[start:end], upper[start:end])

    return bin_coverages, bin_edges


def plot_intervals(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    title: str = "SPCI Prediction Intervals",
    save_path: str | None = None,
) -> None:
    """Plot prediction intervals with true and predicted values.

    Args:
        Y_true: True values of shape (n,).
        Y_pred: Predicted values of shape (n,).
        lower: Lower bounds of shape (n,).
        upper: Upper bounds of shape (n,).
        title: Plot title.
        save_path: If provided, save the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    t = np.arange(len(Y_true))

    ax.fill_between(t, lower, upper, alpha=0.3, color="tab:blue", label="Intervalo")
    ax.plot(t, Y_true, color="black", linewidth=1, label="Y real")
    ax.plot(t, Y_pred, color="tab:red", linewidth=0.8, linestyle="--", label="Y pred")

    ax.set_xlabel("Tiempo (t)")
    ax.set_ylabel("Valor")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
