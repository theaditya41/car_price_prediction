# ============================================================
#  train.py  —  Train & Evaluate Car Price ML Models
# ============================================================

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    TEST_SIZE, RANDOM_STATE,
    RF_PARAMS, GB_PARAMS,
    MODEL_SAVE_PATH,
)
from data_loader import preprocess


# ── Helpers ──────────────────────────────────────────────────

def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "preds": preds,
        "MAE" : mean_absolute_error(y_test, preds),
        "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
        "R2"  : r2_score(y_test, preds),
    }


def print_results(results: dict) -> None:
    print(f"\n{'Model':<25} {'MAE':>8} {'RMSE':>9} {'R²':>9}  {'CV R²':>9}")
    print("─" * 65)
    for name, res in results.items():
        marker = "★" if res.get("best") else " "
        cv = res.get("cv_r2", float("nan"))
        print(f"{marker} {name:<24} {res['MAE']:>8.3f} {res['RMSE']:>9.3f}"
              f" {res['R2']:>9.4f}  {cv:>9.4f}")


# ── Main Training Pipeline ───────────────────────────────────

def train():
    # 1. Load & preprocess
    X, y, _ = preprocess()

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"\n[Train] Train: {len(X_train)}  |  Test: {len(X_test)}")

    # 3. Define models
    models = {
        "Linear Regression" : LinearRegression(),
        "Random Forest"     : RandomForestRegressor(**RF_PARAMS),
        "Gradient Boosting" : GradientBoostingRegressor(**GB_PARAMS),
    }

    results = {}

    # 4. Fit & evaluate each model
    for name, model in models.items():
        print(f"[Train] Fitting {name}...")
        model.fit(X_train, y_train)

        res = evaluate(model, X_test, y_test)
        res["model"] = model

        # 5-fold cross-validation on full dataset
        cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
        res["cv_r2"] = cv_scores.mean()

        results[name] = res

    # 5. Pick best model by R²
    best_name = max(results, key=lambda n: results[n]["R2"])
    for name in results:
        results[name]["best"] = (name == best_name)

    print_results(results)
    print(f"\n★ Best Model : {best_name}  (R² = {results[best_name]['R2']:.4f})")

    # 6. Save best model
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    with open(MODEL_SAVE_PATH, "wb") as f:
        pickle.dump({"name": best_name, "model": results[best_name]["model"]}, f)
    print(f"[Train] Model saved → {MODEL_SAVE_PATH}")

    return results, X_test, y_test


if __name__ == "__main__":
    train()
