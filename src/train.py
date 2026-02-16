"""Script principal de entrenamiento y evaluación SPCI + EnbPI."""

import copy
from pathlib import Path

import numpy as np
import yaml

from src.dataset import load_air_quality, load_climate, load_energy, prepare_time_series
from src.enbpi import EnbPI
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
    "air_quality": load_air_quality,
    "energy": load_energy,
}

ALL_DATASETS = ["climate", "air_quality", "energy"]


def load_config(config_path: str | Path = "configs/default.yaml") -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def _run_method(
    method_name: str,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    predictor: LOOEnsemblePredictor,
    config: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run a conformal prediction method and return predictions + intervals.

    Args:
        method_name: "spci" or "enbpi".
        X_train: Training features.
        Y_train: Training targets.
        X_test: Test features.
        Y_test: Test targets.
        predictor: LOOEnsemblePredictor (will be deep-copied internally).
        config: Full configuration dictionary.

    Returns:
        Tuple of (Y_pred, lower_bounds, upper_bounds).
    """
    alpha = config.get("alpha", 0.1)
    window_size = config.get("window_size", 20)
    pred_copy = copy.deepcopy(predictor)

    if method_name == "spci":
        qrf = QuantileEstimator(
            n_estimators=config.get("qrf", {}).get("n_estimators", 100),
            min_samples_leaf=config.get("qrf", {}).get("min_samples_leaf", 5),
            random_state=config.get("seed", 42),
        )
        model = SPCI(
            alpha=alpha,
            window_size=window_size,
            quantile_estimator=qrf,
            predictor=pred_copy,
        )
    elif method_name == "enbpi":
        model = EnbPI(
            alpha=alpha,
            window_size=window_size,
            predictor=pred_copy,
        )
    else:
        raise ValueError(f"Unknown method: {method_name}")

    model.fit(X_train, Y_train)
    return model.run(X_test, Y_test)


def run_single_dataset(dataset_name: str, config: dict) -> list[dict]:
    """Run all configured methods on a single dataset.

    Args:
        dataset_name: Name of the dataset to run.
        config: Full configuration dictionary.

    Returns:
        List of result dicts, one per method.
    """
    set_seeds(config.get("seed", 42))

    dataset_config = config.get("datasets", {}).get(dataset_name, {})
    methods = config.get("methods", ["spci"])

    # Cargar datos (una sola vez por dataset)
    loader = DATASET_LOADERS[dataset_name]
    df = loader(data_dir=config.get("data_dir", "data"))

    target_col = dataset_config["target"]
    feature_cols = dataset_config["features"]
    train_ratio = config.get("train_ratio", 0.7)

    X_train, Y_train, X_test, Y_test = prepare_time_series(
        df, target_col, feature_cols, train_ratio
    )

    # Crear ensemble base (una sola vez, se clona para cada método)
    predictor = LOOEnsemblePredictor(
        n_bootstraps=config.get("n_bootstraps", 25),
        random_state=config.get("seed", 42),
    )

    alpha = config.get("alpha", 0.1)
    output_dir = Path(config.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    y_test_std = float(np.std(Y_test))

    results = []
    for method_name in methods:
        set_seeds(config.get("seed", 42))

        Y_pred, lower, upper = _run_method(
            method_name, X_train, Y_train, X_test, Y_test, predictor, config
        )

        # Evaluar
        cov = coverage(Y_test, lower, upper)
        width = average_width(lower, upper)
        cond_cov, bin_edges = conditional_coverage(Y_test, lower, upper)

        # Plot individual
        method_label = method_name.upper()
        plot_intervals(
            Y_test,
            Y_pred,
            lower,
            upper,
            title=f"{method_label} - {dataset_name} (α={alpha})",
            save_path=str(output_dir / f"{dataset_name}_{method_name}_intervals.png"),
        )

        results.append({
            "name": dataset_name,
            "method": method_name,
            "coverage": cov,
            "average_width": width,
            "y_test_std": y_test_std,
            "conditional_coverage": cond_cov,
            "bin_edges": bin_edges,
            "Y_test": Y_test,
            "Y_pred": Y_pred,
            "lower": lower,
            "upper": upper,
        })

    return results


def print_comparison_table(results: list[dict], alpha: float) -> None:
    """Print a formatted comparison table of results across methods.

    Args:
        results: List of result dicts from run_single_dataset.
        alpha: Significance level.
    """
    target = 1 - alpha
    print()
    print("=" * 72)
    print(f"Comparison (alpha={alpha}, target coverage={target:.0%})")
    print("=" * 72)
    print(
        f"{'Dataset':<18} {'Method':<10} {'Coverage':>10} "
        f"{'Width/Std':>12} {'Cond. Cov. Std':>16}"
    )
    print("-" * 72)
    for r in results:
        cond_std = np.std(r["conditional_coverage"])
        norm_width = r["average_width"] / r["y_test_std"]
        print(
            f"{r['name']:<18} {r['method']:<10} {r['coverage']:>10.4f} "
            f"{norm_width:>12.4f} {cond_std:>16.4f}"
        )
    print("=" * 72)


def main() -> None:
    """Run the conformal prediction pipeline: load data, train, predict, evaluate."""
    config = load_config()
    alpha = config.get("alpha", 0.1)
    run_all = config.get("run_all", False)
    methods = config.get("methods", ["spci"])

    if run_all:
        datasets_to_run = ALL_DATASETS
    else:
        datasets_to_run = [config.get("dataset", "climate")]

    all_results = []
    for ds_name in datasets_to_run:
        print()
        print("=" * 60)
        print(f"Running on dataset: {ds_name} | Methods: {methods}")
        print("=" * 60)

        ds_results = run_single_dataset(ds_name, config)
        all_results.extend(ds_results)

        for result in ds_results:
            method_label = result["method"].upper()
            print(f"  [{method_label}] Coverage: {result['coverage']:.4f} "
                  f"(target: {1 - alpha:.2f})")
            print(f"  [{method_label}] Avg width: {result['average_width']:.4f}")
            print(f"  [{method_label}] Cond. coverage std: "
                  f"{np.std(result['conditional_coverage']):.4f}")

    # Tabla comparativa y plots (solo si hay múltiples resultados)
    if len(all_results) > 1:
        print_comparison_table(all_results, alpha)

        output_dir = Path(config.get("output_dir", "outputs"))
        plot_comparison_bar(
            all_results, alpha,
            save_path=str(output_dir / "comparison_metrics.png"),
        )
        plot_conditional_coverage_comparison(
            all_results, alpha,
            save_path=str(output_dir / "comparison_conditional_coverage.png"),
        )


if __name__ == "__main__":
    main()
