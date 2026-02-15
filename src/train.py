"""Script principal de entrenamiento y evaluación SPCI."""

from pathlib import Path

import yaml

from src.dataset import load_apple, load_climate, load_stock_djia, prepare_time_series
from src.ensemble import LOOEnsemblePredictor
from src.evaluate import average_width, coverage, plot_intervals
from src.quantile_estimator import QuantileEstimator
from src.spci import SPCI
from src.utils import set_seeds

DATASET_LOADERS = {
    "climate": load_climate,
    "stock_djia": load_stock_djia,
    "apple": load_apple,
}


def load_config(config_path: str | Path = "configs/default.yaml") -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    """Run the SPCI pipeline: load data, train, predict, evaluate."""
    config = load_config()
    set_seeds(config.get("seed", 42))

    dataset_name = config.get("dataset", "climate")
    dataset_config = config.get("datasets", {}).get(dataset_name, {})

    # Cargar datos
    loader = DATASET_LOADERS[dataset_name]
    df = loader(data_dir=config.get("data_dir", "data"))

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
    spci = SPCI(
        alpha=config.get("alpha", 0.1),
        window_size=config.get("window_size", 20),
        quantile_estimator=qrf,
        predictor=predictor,
    )
    spci.fit(X_train, Y_train)
    Y_pred, lower, upper = spci.run(X_test, Y_test)

    # Evaluar
    cov = coverage(Y_test, lower, upper)
    width = average_width(lower, upper)
    print(f"Dataset: {dataset_name}")
    print(f"Cobertura empírica: {cov:.4f} (target: {1 - config.get('alpha', 0.1):.2f})")
    print(f"Ancho promedio: {width:.4f}")

    # Visualizar
    output_dir = Path(config.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_intervals(
        Y_test,
        Y_pred,
        lower,
        upper,
        title=f"SPCI - {dataset_name} (α={config.get('alpha', 0.1)})",
        save_path=str(output_dir / f"{dataset_name}_intervals.png"),
    )


if __name__ == "__main__":
    main()
