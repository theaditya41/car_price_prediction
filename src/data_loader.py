# ============================================================
#  data_loader.py  —  Load & Preprocess Car Price Dataset
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

from config import (
    RAW_DATA_PATH,
    CURRENT_YEAR,
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    df = pd.read_csv(path)
    print(f"[DataLoader] Loaded {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def check_data_quality(df: pd.DataFrame) -> None:
    """Print a quick data-quality report."""
    print("\n── Data Quality Report ──────────────────────────")
    print(f"  Shape        : {df.shape}")
    print(f"  Missing vals : {df.isnull().sum().sum()} total")
    print(f"  Duplicates   : {df.duplicated().sum()}")
    print(f"  Date range   : {df['Year'].min()} – {df['Year'].max()}")
    outlier_kms = (df["Driven_kms"] > 300_000).sum()
    print(f"  Kms > 300k   : {outlier_kms} rows (potential outliers)")
    print("─" * 50)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new predictive features from raw columns."""
    df = df.copy()

    # How old is the car?
    df["Car_Age"] = CURRENT_YEAR - df["Year"]

    # Absolute price drop since purchase
    df["Price_Diff"] = df["Present_Price"] - df["Selling_Price"]

    # Fraction of original value lost
    df["Depreciation_Rate"] = df["Price_Diff"] / df["Present_Price"].replace(0, np.nan)
    df["Depreciation_Rate"] = df["Depreciation_Rate"].fillna(0)

    # Average kilometres driven per year
    df["Km_per_Year"] = df["Driven_kms"] / df["Car_Age"].replace(0, 1)

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode categorical columns and add *_enc versions."""
    df = df.copy()
    le = LabelEncoder()

    df["Fuel_Type_enc"]    = le.fit_transform(df["Fuel_Type"])
    df["Seller_Type_enc"]  = le.fit_transform(df["Selling_type"])
    df["Transmission_enc"] = le.fit_transform(df["Transmission"])

    return df


def get_X_y(df: pd.DataFrame):
    """Return feature matrix X and target vector y."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return X, y


def preprocess(path: str = RAW_DATA_PATH):
    """Full pipeline: load → quality check → engineer → encode."""
    df = load_raw_data(path)
    check_data_quality(df)
    df = engineer_features(df)
    df = encode_categoricals(df)
    X, y = get_X_y(df)
    print(f"[DataLoader] Features: {list(X.columns)}")
    print(f"[DataLoader] Target  : {TARGET_COLUMN}  |  Samples: {len(y)}")
    return X, y, df


if __name__ == "__main__":
    X, y, df = preprocess()
    print(df[FEATURE_COLUMNS + [TARGET_COLUMN]].head())
