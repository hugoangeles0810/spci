"""Script principal de entrenamiento y evaluación SPCI."""

from pathlib import Path

import numpy as np
import yaml

from src.dataset import load_apple, load_climate, load_stock_djia, prepare_time_series
from src.ensemble import LOOEnsemblePredictor
from src.evaluate import (
    average_width,
    conditional_coverage,
    coverage,
    plot_comparison_bar,
    plot_conditional_coverage_comparison,
    plot_intervals,
)
from src.quantile_estimator import QuantileEstimator
from src.spci import SPCI
from src.utils import set_seeds

DATASET_LOADERS = {
    "climate": load_climate,
    "stock_djia": load_stock_djia,
    "apple": load_apple,
}

ALL_DATASETS = ["climate", "stock_djia", "apple"]


def load_config(config_path: str | Path = "configs/default.yaml") -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_single_dataset(dataset_name: str, config: dict) -> dict:
    """Run the SPCI pipeline on a single dataset.

    Args:
        dataset_name: Name of the dataset to run.
        config: Full configuration dictionary.

    Returns:
        Dict with results: name, coverage, average_width, conditional_coverage,
        bin_edges, Y_test, Y_pred, lower, upper.
    """
    set_seeds(config.get("seed", 42))

    dataset_config = config.get("datasets", {}).get(dataset_name, {})

    # Cargar datos
    loader = DATASET_LOADERS[dataset_name]
    loader_kwargs = {"data_dir": config.get("data_dir", "data")}
    if "ticker" in dataset_config:
        loader_kwargs["ticker"] = dataset_config["ticker"]
    df = loader(**loader_kwargs)

    target_col = dataset_config["target"]
    feature_cols = dataset_config["features"]
    train_ratio = config.get("train_ratio", 0.7)

    X_train, Y_train, X_test, Y_test = prepare_time_series(
        df, target_col, feature_cols, train_ratio
    )

    # Crear componentes
    predictor = LOOEnsemblePredictor(
        n_bootstraps=config.get("n_bootstraps", 25),
        random_state=config.get("seed", 42),
    )
    qrf = QuantileEstimator(
        n_estimators=config.get("qrf", {}).get("n_estimators", 100),
        min_samples_leaf=config.get("qrf", {}).get("min_samples_leaf", 5),
        random_state=config.get("seed", 42),
    )

    # Ejecutar SPCI
    alpha = config.get("alpha", 0.1)
    spci = SPCI(
        alpha=alpha,
        window_size=config.get("window_size", 20),
        quantile_estimator=qrf,
        predictor=predictor,
    )
    spci.fit(X_train, Y_train)
    Y_pred, lower, upper = spci.run(X_test, Y_test)

    # Evaluar
    cov = coverage(Y_test, lower, upper)
    width = average_width(lower, upper)
    cond_cov, bin_edges = conditional_coverage(Y_test, lower, upper)

    # Visualizar (plot individual)
    output_dir = Path(config.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_intervals(
        Y_test,
        Y_pred,
        lower,
        upper,
        title=f"SPCI - {dataset_name} (α={alpha})",
        save_path=str(output_dir / f"{dataset_name}_intervals.png"),
    )

    return {
        "name": dataset_name,
        "coverage": cov,
        "average_width": width,
        "conditional_coverage": cond_cov,
        "bin_edges": bin_edges,
        "Y_test": Y_test,
        "Y_pred": Y_pred,
        "lower": lower,
        "upper": upper,
    }


def print_comparison_table(results: list[dict], alpha: float) -> None:
    """Print a formatted comparison table of SPCI results.

    Args:
        results: List of result dicts from run_single_dataset.
        alpha: Significance level.
    """
    target = 1 - alpha
    print()
    print("=" * 60)
    print(f"SPCI Comparison (alpha={alpha}, target coverage={target:.0%})")
    print("=" * 60)
    print(f"{'Dataset':<18} {'Coverage':>10} {'Avg Width':>12} {'Cond. Cov. Std':>16}")
    print("-" * 60)
    for r in results:
        cond_std = np.std(r["conditional_coverage"])
        print(
            f"{r['name']:<18} {r['coverage']:>10.4f} "
            f"{r['average_width']:>12.4f} {cond_std:>16.4f}"
        )
    print("=" * 60)


def main() -> None:
    """Run the SPCI pipeline: load data, train, predict, evaluate."""
    config = load_config()
    alpha = config.get("alpha", 0.1)
    run_all = config.get("run_all", False)

    if run_all:
        datasets_to_run = ALL_DATASETS
    else:
        datasets_to_run = [config.get("dataset", "climate")]

    results = []
    for ds_name in datasets_to_run:
        print()
        print("=" * 60)
        print(f"Running SPCI on dataset: {ds_name}")
        print("=" * 60)

        result = run_single_dataset(ds_name, config)
        results.append(result)

        print(f"  Coverage: {result['coverage']:.4f} (target: {1 - alpha:.2f})")
        print(f"  Avg width: {result['average_width']:.4f}")
        print(f"  Cond. coverage std: {np.std(result['conditional_coverage']):.4f}")

    # Tabla comparativa y plots de comparación (solo si hay múltiples datasets)
    if len(results) > 1:
        print_comparison_table(results, alpha)

        output_dir = Path(config.get("output_dir", "outputs"))
        plot_comparison_bar(
            results, alpha,
            save_path=str(output_dir / "comparison_metrics.png"),
        )
        plot_conditional_coverage_comparison(
            results, alpha,
            save_path=str(output_dir / "comparison_conditional_coverage.png"),
        )


if __name__ == "__main__":
    main()
