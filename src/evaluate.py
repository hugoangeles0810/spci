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
        bin_coverages[i] = coverage(
            Y_true[start:end], lower[start:end], upper[start:end]
        )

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


def plot_comparison_bar(
    results: list[dict],
    alpha: float,
    save_path: str | None = None,
) -> None:
    """Plot bar charts comparing coverage and average width across datasets.

    Args:
        results: List of result dicts with keys 'name', 'coverage', 'average_width'.
        alpha: Significance level (for target coverage line).
        save_path: If provided, save the figure to this path.
    """
    names = [r["name"] for r in results]
    coverages = [r["coverage"] for r in results]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"][:len(names)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Cobertura
    bars1 = ax1.bar(names, coverages, color=colors, alpha=0.8)
    target_label = f"Target ({1 - alpha:.0%})"
    ax1.axhline(y=1 - alpha, color="red", linestyle="--", label=target_label)
    ax1.set_ylabel("Cobertura empírica")
    ax1.set_title("Cobertura por dataset")
    ax1.set_ylim(0, 1.05)
    ax1.legend()
    for bar, val in zip(bars1, coverages):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}",
                 ha="center", va="bottom", fontsize=10)

    # Ancho normalizado (width / std del target)
    norm_widths = [r["average_width"] / r["y_test_std"] for r in results]
    bars2 = ax2.bar(names, norm_widths, color=colors, alpha=0.8)
    ax2.set_ylabel("Ancho / Std(Y)")
    ax2.set_title("Ancho normalizado de intervalos por dataset")
    for bar, val in zip(bars2, norm_widths):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.2f}",
                 ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_conditional_coverage_comparison(
    results: list[dict],
    alpha: float,
    save_path: str | None = None,
) -> None:
    """Plot conditional coverage across time bins for each dataset.

    Args:
        results: List of result dicts with keys 'name',
            'conditional_coverage', 'bin_edges'.
        alpha: Significance level (for target coverage line).
        save_path: If provided, save the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for i, r in enumerate(results):
        cov = r["conditional_coverage"]
        n_bins = len(cov)
        ax.plot(range(n_bins), cov, marker="o", color=colors[i % len(colors)],
                label=r["name"], linewidth=1.5)

    ax.axhline(y=1 - alpha, color="red", linestyle="--", linewidth=1,
               label=f"Target ({1 - alpha:.0%})")
    ax.set_xlabel("Bin temporal")
    ax.set_ylabel("Cobertura condicional")
    ax.set_title("Cobertura condicional por segmento temporal")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
