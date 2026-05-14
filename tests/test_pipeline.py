# ============================================================
#  tests/test_pipeline.py  —  Unit Tests for ML Pipeline
# ============================================================

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import numpy as np
import pandas as pd

from data_loader import load_raw_data, engineer_features, encode_categoricals, get_X_y
from evaluate    import regression_report, compare_models
from config      import FEATURE_COLUMNS, TARGET_COLUMN


# ── Fixtures ─────────────────────────────────────────────────

@pytest.fixture
def raw_df():
    return load_raw_data()

@pytest.fixture
def processed_df(raw_df):
    df = engineer_features(raw_df)
    df = encode_categoricals(df)
    return df


# ── Data Loading Tests ────────────────────────────────────────

def test_load_returns_dataframe(raw_df):
    assert isinstance(raw_df, pd.DataFrame)

def test_expected_columns(raw_df):
    expected = {"Car_Name", "Year", "Selling_Price", "Present_Price",
                "Driven_kms", "Fuel_Type", "Selling_type", "Transmission", "Owner"}
    assert expected.issubset(set(raw_df.columns))

def test_no_missing_values(raw_df):
    assert raw_df.isnull().sum().sum() == 0

def test_selling_price_positive(raw_df):
    assert (raw_df["Selling_Price"] > 0).all()

def test_present_price_positive(raw_df):
    assert (raw_df["Present_Price"] > 0).all()


# ── Feature Engineering Tests ─────────────────────────────────

def test_car_age_created(processed_df):
    assert "Car_Age" in processed_df.columns

def test_car_age_positive(processed_df):
    assert (processed_df["Car_Age"] > 0).all()

def test_depreciation_rate_range(processed_df):
    rate = processed_df["Depreciation_Rate"]
    assert rate.between(-0.1, 1.5).all(), "Depreciation rate out of expected range"

def test_km_per_year_positive(processed_df):
    assert (processed_df["Km_per_Year"] >= 0).all()

def test_encoded_columns_exist(processed_df):
    for col in ["Fuel_Type_enc", "Seller_Type_enc", "Transmission_enc"]:
        assert col in processed_df.columns


# ── Feature Matrix Tests ──────────────────────────────────────

def test_get_X_y_shape(processed_df):
    X, y = get_X_y(processed_df)
    assert X.shape[1] == len(FEATURE_COLUMNS)
    assert len(X) == len(y)

def test_no_nan_in_features(processed_df):
    X, _ = get_X_y(processed_df)
    assert not X.isnull().any().any()


# ── Evaluation Utility Tests ──────────────────────────────────

def test_regression_report_returns_dict():
    y_true = np.array([3.0, 5.0, 7.0, 2.0])
    y_pred = np.array([3.1, 4.9, 6.8, 2.2])
    report = regression_report(y_true, y_pred, "TestModel")
    assert isinstance(report, dict)
    assert all(k in report for k in ["MAE", "RMSE", "R2", "MAPE"])
    assert report["R2"] > 0.9

def test_compare_models_returns_dataframe():
    dummy = {
        "ModelA": {"MAE": 1.0, "RMSE": 1.5, "R2": 0.85, "cv_r2": 0.83},
        "ModelB": {"MAE": 0.5, "RMSE": 0.8, "R2": 0.95, "cv_r2": 0.94},
    }
    df = compare_models(dummy)
    assert isinstance(df, pd.DataFrame)
    assert df.iloc[0]["R²"] >= df.iloc[1]["R²"]   # sorted descending


# ── Run ───────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
