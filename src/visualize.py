# ============================================================
#  visualize.py  —  All Plots for Car Price Prediction Project
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from config import OUTPUT_DIR, TARGET_COLUMN, FEATURE_COLUMNS

sns.set_theme(style="darkgrid", palette="muted")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── 1. EDA Plots ─────────────────────────────────────────────

def plot_eda(df: pd.DataFrame, save: bool = True) -> None:
    """Distribution and relationship plots on the raw dataset."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("EDA — Car Price Dataset", fontsize=16, fontweight="bold")

    # Selling Price distribution
    axes[0, 0].hist(df["Selling_Price"], bins=30, color="#1abc9c", edgecolor="white")
    axes[0, 0].set_title("Selling Price Distribution")
    axes[0, 0].set_xlabel("Lakhs")

    # Present Price vs Selling Price
    axes[0, 1].scatter(df["Present_Price"], df["Selling_Price"],
                       alpha=0.5, color="#e67e22", edgecolors="k", linewidths=0.3)
    axes[0, 1].set_title("Present Price vs Selling Price")
    axes[0, 1].set_xlabel("Present Price (Lakhs)")
    axes[0, 1].set_ylabel("Selling Price (Lakhs)")

    # Driven KMs distribution (log scale)
    axes[0, 2].hist(df["Driven_kms"], bins=30, color="#3498db", edgecolor="white")
    axes[0, 2].set_title("Kilometres Driven")
    axes[0, 2].set_xlabel("KMs")

    # Selling Price by Fuel Type
    sns.boxplot(data=df, x="Fuel_Type", y="Selling_Price",
                palette="Set2", ax=axes[1, 0])
    axes[1, 0].set_title("Price by Fuel Type")

    # Selling Price by Transmission
    sns.boxplot(data=df, x="Transmission", y="Selling_Price",
                palette="Set3", ax=axes[1, 1])
    axes[1, 1].set_title("Price by Transmission")

    # Correlation heatmap (numeric only)
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()
    sns.heatmap(corr[["Selling_Price"]].sort_values("Selling_Price", ascending=False),
                annot=True, fmt=".2f", cmap="coolwarm",
                ax=axes[1, 2], cbar=False)
    axes[1, 2].set_title("Correlation with Selling Price")

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "eda_plots.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Saved → {path}")
    plt.show()


# ── 2. Model Performance Plots ────────────────────────────────

def plot_model_results(results: dict, y_test, save: bool = True) -> None:
    """Actual vs Predicted, Residuals, Feature Importance, Model Comparison."""
    best_name = max(results, key=lambda n: results[n]["R2"])
    best      = results[best_name]

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Model Performance — Car Price Prediction",
                 fontsize=16, fontweight="bold")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # ── Actual vs Predicted ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(y_test, best["preds"], alpha=0.6,
                color="#e74c3c", edgecolors="k", linewidths=0.3)
    lims = [min(y_test.min(), best["preds"].min()),
            max(y_test.max(), best["preds"].max())]
    ax1.plot(lims, lims, "k--", linewidth=1.5, label="Perfect fit")
    ax1.set_xlabel("Actual Price (Lakhs)")
    ax1.set_ylabel("Predicted Price (Lakhs)")
    ax1.set_title(f"Actual vs Predicted\n{best_name}")
    ax1.legend()

    # ── Residuals ──
    ax2 = fig.add_subplot(gs[0, 1])
    residuals = np.array(y_test) - best["preds"]
    ax2.hist(residuals, bins=25, color="#3498db", edgecolor="white", alpha=0.85)
    ax2.axvline(0, color="red", linestyle="--", linewidth=1.5)
    ax2.set_xlabel("Residual (Actual − Predicted)")
    ax2.set_ylabel("Count")
    ax2.set_title("Residual Distribution")

    # ── Feature Importance ──
    ax3 = fig.add_subplot(gs[1, 0])
    if hasattr(best["model"], "feature_importances_"):
        imp = pd.DataFrame({
            "Feature"   : FEATURE_COLUMNS,
            "Importance": best["model"].feature_importances_,
        }).sort_values("Importance")
        ax3.barh(imp["Feature"], imp["Importance"],
                 color=sns.color_palette("viridis", len(imp)))
        ax3.set_title(f"Feature Importance\n{best_name}")
    else:
        coef = pd.Series(best["model"].coef_, index=FEATURE_COLUMNS).abs().sort_values()
        ax3.barh(coef.index, coef.values, color="#8e44ad")
        ax3.set_title("Feature Coefficients (abs)")

    # ── Model Comparison ──
    ax4 = fig.add_subplot(gs[1, 1])
    names  = list(results.keys())
    r2s    = [results[n]["R2"] for n in names]
    colors = ["#27ae60" if n == best_name else "#bdc3c7" for n in names]
    bars   = ax4.bar(names, r2s, color=colors, edgecolor="white", width=0.5)
    ax4.set_ylim(0, 1.08)
    ax4.set_ylabel("R² Score")
    ax4.set_title("Model Comparison (R²)")
    for bar, score in zip(bars, r2s):
        ax4.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.01,
                 f"{score:.4f}", ha="center", va="bottom", fontsize=10)

    if save:
        path = os.path.join(OUTPUT_DIR, "model_results.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Saved → {path}")
    plt.show()


# ── 3. Feature Engineering Plots ─────────────────────────────

def plot_feature_engineering(df: pd.DataFrame, save: bool = True) -> None:
    """Visualise engineered features."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Engineered Features", fontsize=14, fontweight="bold")

    axes[0].scatter(df["Car_Age"], df["Selling_Price"],
                    alpha=0.5, color="#9b59b6", edgecolors="k", linewidths=0.3)
    axes[0].set_xlabel("Car Age (years)")
    axes[0].set_ylabel("Selling Price (Lakhs)")
    axes[0].set_title("Car Age vs Selling Price")

    axes[1].scatter(df["Depreciation_Rate"], df["Selling_Price"],
                    alpha=0.5, color="#e67e22", edgecolors="k", linewidths=0.3)
    axes[1].set_xlabel("Depreciation Rate")
    axes[1].set_title("Depreciation Rate vs Selling Price")

    axes[2].scatter(df["Km_per_Year"], df["Selling_Price"],
                    alpha=0.5, color="#1abc9c", edgecolors="k", linewidths=0.3)
    axes[2].set_xlabel("Km per Year")
    axes[2].set_title("Km/Year vs Selling Price")

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "feature_engineering.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Saved → {path}")
    plt.show()


if __name__ == "__main__":
    # Quick demo using raw data
    import sys
    sys.path.insert(0, ".")
    from data_loader import preprocess
    _, _, df = preprocess()
    plot_eda(df)
    plot_feature_engineering(df)
