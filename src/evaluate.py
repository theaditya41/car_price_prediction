# ============================================================
#  evaluate.py  —  Detailed Model Evaluation Utilities
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)
from sklearn.model_selection import cross_val_score


def regression_report(y_true, y_pred, model_name: str = "Model") -> dict:
    """
    Print a comprehensive regression evaluation report.

    Returns a dict with all metric values.
    """
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100  # as %

    print(f"\n{'='*50}")
    print(f"  Evaluation Report — {model_name}")
    print(f"{'='*50}")
    print(f"  MAE   (Mean Abs Error)        : {mae:.4f} Lakhs")
    print(f"  RMSE  (Root Mean Sq Error)    : {rmse:.4f} Lakhs")
    print(f"  MSE   (Mean Squared Error)    : {mse:.4f}")
    print(f"  R²    (Coefficient of Det.)   : {r2:.4f}  ({r2*100:.1f}%)")
    print(f"  MAPE  (Mean Abs % Error)      : {mape:.2f}%")
    print(f"{'='*50}\n")

    return {"MAE": mae, "RMSE": rmse, "MSE": mse, "R2": r2, "MAPE": mape}


def cross_validate(model, X, y, cv: int = 5) -> dict:
    """Run k-fold cross-validation and return summary stats."""
    r2_scores  = cross_val_score(model, X, y, cv=cv, scoring="r2")
    mae_scores = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")

    print(f"\n── {cv}-Fold Cross-Validation ──────────────────────")
    print(f"  R²   per fold : {[round(s, 4) for s in r2_scores]}")
    print(f"  R²   mean     : {r2_scores.mean():.4f} ± {r2_scores.std():.4f}")
    print(f"  MAE  per fold : {[round(s, 4) for s in mae_scores]}")
    print(f"  MAE  mean     : {mae_scores.mean():.4f} ± {mae_scores.std():.4f}")
    print("─" * 50)

    return {
        "cv_r2_mean" : r2_scores.mean(),
        "cv_r2_std"  : r2_scores.std(),
        "cv_mae_mean": mae_scores.mean(),
        "cv_mae_std" : mae_scores.std(),
    }


def compare_models(results: dict) -> pd.DataFrame:
    """
    Build a tidy comparison DataFrame from a results dict.

    Expected format:  results[model_name] = {MAE, RMSE, R2, cv_r2}
    """
    rows = []
    for name, res in results.items():
        rows.append({
            "Model"  : name,
            "MAE"    : round(res["MAE"],  4),
            "RMSE"   : round(res["RMSE"], 4),
            "R²"     : round(res["R2"],   4),
            "CV R²"  : round(res.get("cv_r2", float("nan")), 4),
        })
    df = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
    df.index += 1  # rank from 1
    print("\n── Model Comparison Table ──────────────────────────")
    print(df.to_string())
    return df
