# ============================================================
#  predict.py  —  Load Saved Model & Predict Selling Price
# ============================================================

import pickle
import pandas as pd
import numpy as np

from config import MODEL_SAVE_PATH, FEATURE_COLUMNS, CURRENT_YEAR


def load_model(path: str = MODEL_SAVE_PATH):
    """Load the saved best model from disk."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    print(f"[Predict] Loaded model : {payload['name']}")
    return payload["model"], payload["name"]


def build_sample(
    present_price   : float,
    driven_kms      : int,
    year            : int,
    fuel_type       : str  = "Petrol",   # Petrol / Diesel / CNG
    seller_type     : str  = "Dealer",   # Dealer / Individual
    transmission    : str  = "Manual",   # Manual / Automatic
    owner           : int  = 0,
) -> pd.DataFrame:
    """
    Build a one-row feature DataFrame ready for prediction.

    Encoding mirrors LabelEncoder alphabetical order:
      Fuel_Type    : CNG=0, Diesel=1, Petrol=2
      Selling_type : Dealer=0, Individual=1
      Transmission : Automatic=0, Manual=1
    """
    fuel_map    = {"CNG": 0, "Diesel": 1, "Petrol": 2}
    seller_map  = {"Dealer": 0, "Individual": 1}
    trans_map   = {"Automatic": 0, "Manual": 1}

    car_age  = CURRENT_YEAR - year
    km_yr    = driven_kms / max(car_age, 1)

    # Estimate depreciation (no Selling_Price known yet, use 30% default)
    depr_rate = 0.30

    row = {
        "Car_Age"          : car_age,
        "Present_Price"    : present_price,
        "Driven_kms"       : driven_kms,
        "Fuel_Type_enc"    : fuel_map.get(fuel_type, 2),
        "Seller_Type_enc"  : seller_map.get(seller_type, 0),
        "Transmission_enc" : trans_map.get(transmission, 1),
        "Owner"            : owner,
        "Km_per_Year"      : km_yr,
        "Depreciation_Rate": depr_rate,
    }
    return pd.DataFrame([row])[FEATURE_COLUMNS]


def predict_price(
    present_price : float,
    driven_kms    : int,
    year          : int,
    fuel_type     : str = "Petrol",
    seller_type   : str = "Dealer",
    transmission  : str = "Manual",
    owner         : int = 0,
) -> float:
    """End-to-end prediction: inputs → estimated selling price (Lakhs)."""
    model, name = load_model()
    sample      = build_sample(present_price, driven_kms, year,
                               fuel_type, seller_type, transmission, owner)
    price = model.predict(sample)[0]
    price = max(price, 0.0)     # selling price cannot be negative
    print(f"\n── Prediction ──────────────────────────────────")
    print(f"  Model used      : {name}")
    print(f"  Present Price   : ₹{present_price:.2f} Lakhs")
    print(f"  Year / Age      : {year} ({CURRENT_YEAR - year} yrs old)")
    print(f"  Driven          : {driven_kms:,} km")
    print(f"  Fuel / Trans    : {fuel_type} / {transmission}")
    print(f"  Seller / Owner  : {seller_type} / {owner} prev owner(s)")
    print(f"  ► Predicted Price: ₹ {price:.2f} Lakhs")
    print("─" * 50)
    return price


# ── Demo ─────────────────────────────────────────────────────
if __name__ == "__main__":
    predict_price(
        present_price = 9.85,
        driven_kms    = 40_000,
        year          = 2021,
        fuel_type     = "Petrol",
        seller_type   = "Dealer",
        transmission  = "Manual",
        owner         = 0,
    )
