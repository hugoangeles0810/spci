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
    raise NotImplementedError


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
    raise NotImplementedError


def load_apple(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load Apple Stock Prices dataset.

    Args:
        data_dir: Path to the data directory.

    Returns:
        DataFrame with Apple stock data.
    """
    raise NotImplementedError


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
    raise NotImplementedError
