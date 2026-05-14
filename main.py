# ============================================================
#  main.py  —  Entry Point: Full Pipeline (EDA → Train → Eval)
# ============================================================

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader import preprocess
from train       import train
from evaluate    import regression_report, cross_validate, compare_models
from visualize   import plot_eda, plot_feature_engineering, plot_model_results
from predict     import predict_price


def main():
    print("\n" + "=" * 60)
    print("   CAR PRICE PREDICTION — FULL ML PIPELINE")
    print("=" * 60)

    # ── Step 1: Load & preprocess ────────────────────────────
    print("\n[1/5] Loading & Preprocessing Data...")
    X, y, df = preprocess()

    # ── Step 2: EDA Plots ────────────────────────────────────
    print("\n[2/5] Generating EDA & Feature Engineering Plots...")
    plot_eda(df, save=True)
    plot_feature_engineering(df, save=True)

    # ── Step 3: Train all models ─────────────────────────────
    print("\n[3/5] Training Models...")
    results, X_test, y_test = train()

    # ── Step 4: Evaluate best model ──────────────────────────
    print("\n[4/5] Evaluating Models...")
    import numpy as np
    from sklearn.metrics import r2_score

    best_name  = max(results, key=lambda n: results[n]["R2"])
    best_model = results[best_name]["model"]
    best_preds = results[best_name]["preds"]

    regression_report(y_test, best_preds, model_name=best_name)
    cross_validate(best_model, X, y, cv=5)
    compare_models(results)

    # ── Step 5: Visualise results ────────────────────────────
    print("\n[5/5] Saving Result Plots...")
    plot_model_results(results, y_test, save=True)

    # ── Bonus: Demo Prediction ───────────────────────────────
    print("\n── Demo Prediction ──────────────────────────────────")
    predict_price(
        present_price = 9.85,
        driven_kms    = 40_000,
        year          = 2021,
        fuel_type     = "Petrol",
        seller_type   = "Dealer",
        transmission  = "Manual",
        owner         = 0,
    )

    print("\n✓ Pipeline complete.  Check the outputs/ folder for all saved plots.")
    print("=" * 60)


if __name__ == "__main__":
    main()
