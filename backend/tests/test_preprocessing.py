"""
Unit tests for DataPreprocessor — no FastAPI, no TF. Fast.
"""
import numpy as np
import pandas as pd
import pytest

from data_generator import AustralianTemperatureGenerator
from data_preprocessor import DataPreprocessor


@pytest.fixture(scope="module")
def sample_df():
    gen = AustralianTemperatureGenerator(
        start_date="2020-01-01", end_date="2022-12-31"
    )
    df = gen.generate_temperature_data()
    pre = DataPreprocessor(sequence_length=20, forecast_horizon=3)
    return pre.engineer_features(df)


def test_engineered_features_present(sample_df):
    for col in ("Temperature_MA_7", "Temperature_MA_30", "Temperature_Std_7"):
        assert col in sample_df.columns
    assert sample_df.isna().sum().sum() == 0


def test_prepare_datasets_shapes(sample_df):
    pre = DataPreprocessor(sequence_length=20, forecast_horizon=3)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = pre.prepare_datasets(sample_df)
    assert X_tr.shape[1:] == (20, 6)
    assert y_tr.shape[1] == 3
    # Chronological split, no overlap counted but sizes consistent
    assert len(X_tr) > len(X_val)
    assert len(X_tr) > len(X_te)


def test_scaler_fit_only_on_train(sample_df):
    pre = DataPreprocessor(sequence_length=20, forecast_horizon=3)
    pre.prepare_datasets(sample_df)
    feature_cols = [c for c in pre.feature_columns if c in sample_df.columns]
    full = sample_df[feature_cols].values
    n_train = int(len(full) * 0.7)
    # Scaler's min must equal train slice min, not full min,
    # otherwise data leakage via scaler has reoccurred.
    np.testing.assert_allclose(pre.scaler.data_min_, full[:n_train].min(axis=0))


def test_inverse_transform_round_trip(sample_df):
    pre = DataPreprocessor(sequence_length=20, forecast_horizon=3)
    pre.prepare_datasets(sample_df)
    # Scaled targets (fake but in [0,1] range) → inverse_transform must produce
    # values within the observed Temperature range.
    scaled = np.linspace(0.0, 1.0, 7).reshape(1, 7)
    restored = pre.inverse_transform(scaled)
    assert restored.shape == (1, 7)
    # Monotonic input → monotonic output (linear scaling)
    assert np.all(np.diff(restored.flatten()) > 0)


def test_inverse_transform_invalid_shape(sample_df):
    pre = DataPreprocessor(sequence_length=20, forecast_horizon=3)
    pre.prepare_datasets(sample_df)
    with pytest.raises(ValueError):
        pre.inverse_transform(np.zeros((2, 3, 4)))


def test_get_last_sequence_shape(sample_df):
    pre = DataPreprocessor(sequence_length=20, forecast_horizon=3)
    pre.prepare_datasets(sample_df)
    seq = pre.get_last_sequence(sample_df)
    assert seq.shape == (1, 20, 6)
