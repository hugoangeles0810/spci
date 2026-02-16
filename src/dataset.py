"""Carga y preprocesamiento de datasets de series temporales."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_climate(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load the Daily Climate (Delhi) dataset.

    Args:
        data_dir: Path to the data directory.

    Returns:
        DataFrame with climate data.
    """
    climate_dir = Path(data_dir) / "climate"
    df_train = pd.read_csv(climate_dir / "DailyDelhiClimateTrain.csv")
    df_test = pd.read_csv(climate_dir / "DailyDelhiClimateTest.csv")
    df = pd.concat([df_train, df_test], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    numeric_cols = ["meantemp", "humidity", "wind_speed", "meanpressure"]
    df = df.dropna(subset=numeric_cols).reset_index(drop=True)
    return df


def load_air_quality(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load the Air Quality (UCI) dataset from an Italian city.

    Args:
        data_dir: Path to the data directory.

    Returns:
        DataFrame with air quality data.
    """
    filepath = Path(data_dir) / "air_quality" / "AirQuality.csv"
    df = pd.read_csv(filepath, sep=";", decimal=",")

    # Eliminar columnas y filas completamente vacías (trailing)
    df = df.dropna(axis=1, how="all")
    df = df.dropna(axis=0, how="all")

    # Combinar Date + Time → datetime
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S"
    )
    df = df.drop(columns=["Date", "Time"])

    # Reemplazar valor sentinela -200 → NaN en columnas numéricas
    numeric_cols = [
        "CO(GT)",
        "PT08.S1(CO)",
        "PT08.S2(NMHC)",
        "PT08.S3(NOx)",
        "PT08.S4(NO2)",
        "PT08.S5(O3)",
        "T",
        "RH",
        "AH",
    ]
    for col in numeric_cols:
        df[col] = df[col].replace(-200, np.nan)

    df = df.dropna(subset=numeric_cols).reset_index(drop=True)
    df = df.sort_values("datetime").reset_index(drop=True)
    return df


def load_energy(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load the Energy Consumption (PJM-AEP) dataset.

    Resamples hourly data to daily mean and adds temporal features.

    Args:
        data_dir: Path to the data directory.

    Returns:
        DataFrame with daily energy consumption data.
    """
    filepath = Path(data_dir) / "energy" / "AEP_hourly.csv"
    df = pd.read_csv(filepath)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.set_index("Datetime")

    # Resamplear a diario (media)
    daily = df.resample("D").mean()
    daily = daily.rename(columns={"AEP_MW": "consumption"})
    daily = daily.reset_index()
    daily = daily.rename(columns={"Datetime": "date"})

    # Feature engineering
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["lag_1"] = daily["consumption"].shift(1)
    daily["lag_7"] = daily["consumption"].shift(7)

    # Eliminar filas con NaN (primeras 7 por lags)
    daily = daily.dropna().reset_index(drop=True)
    daily = daily.sort_values("date").reset_index(drop=True)
    return daily


def prepare_time_series(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    train_ratio: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare time series data for training and testing.

    Splits data chronologically (no shuffle) and returns feature/target arrays.

    Args:
        df: Input DataFrame.
        target_col: Name of the target column.
        feature_cols: List of feature column names.
        train_ratio: Fraction of data used for training.

    Returns:
        Tuple of (X_train, Y_train, X_test, Y_test) as numpy arrays.
    """
    X = df[feature_cols].values
    Y = df[target_col].values
    split_idx = int(len(df) * train_ratio)
    X_train, Y_train = X[:split_idx], Y[:split_idx]
    X_test, Y_test = X[split_idx:], Y[split_idx:]
    return X_train, Y_train, X_test, Y_test
