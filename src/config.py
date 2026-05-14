# ============================================================
#  config.py  —  Central Configuration for Car Price Project
# ============================================================

import os

# ── Paths ────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

RAW_DATA_PATH   = os.path.join(DATA_DIR, "car_data.csv")
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "best_model.pkl")

# ── Dataset ──────────────────────────────────────────────────
CURRENT_YEAR = 2026

TARGET_COLUMN = "Selling_Price"

CATEGORICAL_COLUMNS = ["Fuel_Type", "Selling_type", "Transmission"]

FEATURE_COLUMNS = [
    "Car_Age",
    "Present_Price",
    "Driven_kms",
    "Fuel_Type_enc",
    "Seller_Type_enc",
    "Transmission_enc",
    "Owner",
    "Km_per_Year",
    "Depreciation_Rate",
]

# ── Model Training ────────────────────────────────────────────
TEST_SIZE    = 0.2
RANDOM_STATE = 42

# ── Model Hyperparameters ─────────────────────────────────────
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth"   : 10,
    "random_state": RANDOM_STATE,
}

GB_PARAMS = {
    "n_estimators" : 200,
    "learning_rate": 0.05,
    "max_depth"    : 4,
    "random_state" : RANDOM_STATE,
}
