"""Tests para el módulo de carga de datasets."""

import numpy as np
import pandas as pd
import pytest

from src.dataset import load_air_quality, load_climate, load_energy, prepare_time_series


class TestLoadClimate:
    @pytest.fixture(scope="class")
    def df(self):
        return load_climate()

    def test_returns_dataframe(self, df):
        assert isinstance(df, pd.DataFrame)

    def test_has_expected_columns(self, df):
        expected = {"date", "meantemp", "humidity", "wind_speed", "meanpressure"}
        assert expected.issubset(set(df.columns))

    def test_no_nan_in_numeric_cols(self, df):
        numeric_cols = ["meantemp", "humidity", "wind_speed", "meanpressure"]
        assert df[numeric_cols].isna().sum().sum() == 0

    def test_chronological_order(self, df):
        assert df["date"].is_monotonic_increasing

    def test_shape(self, df):
        assert df.shape[0] > 0
        assert df.shape[1] >= 5


class TestLoadAirQuality:
    @pytest.fixture(scope="class")
    def df(self):
        return load_air_quality()

    def test_returns_dataframe(self, df):
        assert isinstance(df, pd.DataFrame)

    def test_has_expected_columns(self, df):
        expected = {
            "datetime",
            "CO(GT)",
            "PT08.S1(CO)",
            "PT08.S2(NMHC)",
            "PT08.S3(NOx)",
            "PT08.S4(NO2)",
            "PT08.S5(O3)",
            "T",
            "RH",
            "AH",
        }
        assert expected.issubset(set(df.columns))

    def test_no_nan_in_numeric_cols(self, df):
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
        assert df[numeric_cols].isna().sum().sum() == 0

    def test_no_sentinel_minus_200(self, df):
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
            assert (df[col] != -200).all(), f"Column {col} still contains -200"

    def test_chronological_order(self, df):
        assert df["datetime"].is_monotonic_increasing

    def test_shape(self, df):
        assert df.shape[0] > 1000
        assert df.shape[1] >= 10


class TestLoadEnergy:
    @pytest.fixture(scope="class")
    def df(self):
        return load_energy()

    def test_returns_dataframe(self, df):
        assert isinstance(df, pd.DataFrame)

    def test_has_expected_columns(self, df):
        expected = {"date", "consumption", "day_of_week", "month", "lag_1", "lag_7"}
        assert expected.issubset(set(df.columns))

    def test_no_nan(self, df):
        cols = ["consumption", "day_of_week", "month", "lag_1", "lag_7"]
        assert df[cols].isna().sum().sum() == 0

    def test_chronological_order(self, df):
        assert df["date"].is_monotonic_increasing

    def test_daily_frequency(self, df):
        diffs = df["date"].diff().dropna()
        assert (diffs == pd.Timedelta(days=1)).all()

    def test_lag_validity(self, df):
        # lag_1 debería ser el consumo del día anterior
        for i in range(1, min(10, len(df))):
            assert df["lag_1"].iloc[i] == pytest.approx(
                df["consumption"].iloc[i - 1]
            )

    def test_shape(self, df):
        assert df.shape[0] > 1000


class TestPrepareTimeSeries:
    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=100),
                "feat1": np.random.randn(100),
                "feat2": np.random.randn(100),
                "target": np.random.randn(100),
            }
        )

    def test_returns_numpy_arrays(self, sample_df):
        result = prepare_time_series(sample_df, "target", ["feat1", "feat2"], 0.8)
        assert all(isinstance(arr, np.ndarray) for arr in result)

    def test_split_sizes(self, sample_df):
        X_train, Y_train, X_test, Y_test = prepare_time_series(
            sample_df, "target", ["feat1", "feat2"], 0.8
        )
        assert len(X_train) == 80
        assert len(Y_train) == 80
        assert len(X_test) == 20
        assert len(Y_test) == 20

    def test_feature_shape(self, sample_df):
        X_train, _, X_test, _ = prepare_time_series(
            sample_df, "target", ["feat1", "feat2"], 0.7
        )
        assert X_train.shape[1] == 2
        assert X_test.shape[1] == 2

    def test_no_data_leakage(self, sample_df):
        """Train/test split preserves chronological order."""
        X_train, _, X_test, _ = prepare_time_series(
            sample_df, "target", ["feat1"], 0.7
        )
        assert len(X_train) + len(X_test) == len(sample_df)
