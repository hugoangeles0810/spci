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


def load_stock_djia(
    data_dir: str | Path = "data", ticker: str = "AAPL"
) -> pd.DataFrame:
    """Load DJIA 30 Stock dataset for a specific ticker.

    Args:
        data_dir: Path to the data directory.
        ticker: Stock ticker symbol to load.

    Returns:
        DataFrame with stock data.
    """
    filename = f"{ticker}_2006-01-01_to_2018-01-01.csv"
    df = pd.read_csv(Path(data_dir) / "stock_djia" / filename)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df.dropna(subset=numeric_cols).reset_index(drop=True)
    return df


def load_apple(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load Apple Stock Prices dataset.

    Args:
        data_dir: Path to the data directory.

    Returns:
        DataFrame with Apple stock data.
    """
    df = pd.read_csv(Path(data_dir) / "apple" / "AAPL.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    numeric_cols = ["open", "high", "low", "close", "volume", "adjClose"]
    df = df.dropna(subset=numeric_cols).reset_index(drop=True)
    return df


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
