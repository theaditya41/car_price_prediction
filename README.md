# 🚗 Car Price Prediction with Machine Learning

**Task 3 — Internship ML Project**

> Predict the resale price of a used car based on its age, mileage, fuel type, transmission, and more using three regression models.

---

## 📁 Project Structure

```
car_price_prediction/
│
├── data/
│   └── car_data.csv              ← Raw dataset (301 records, 9 columns)
│
├── src/
│   ├── config.py                 ← Paths, hyperparameters, constants
│   ├── data_loader.py            ← Load, validate, engineer, encode
│   ├── train.py                  ← Train & compare 3 ML models
│   ├── evaluate.py               ← Metrics, cross-validation, comparison table
│   ├── predict.py                ← Load saved model & predict new car price
│   └── visualize.py              ← EDA, feature, and model result plots
│
├── models/
│   └── best_model.pkl            ← Saved best model (auto-created on train)
│
├── outputs/
│   ├── eda_plots.png             ← Distributions & correlations
│   ├── feature_engineering.png   ← Engineered feature vs price charts
│   └── model_results.png         ← Actual vs Predicted, residuals, importance
│
├── tests/
│   └── test_pipeline.py          ← 14 pytest unit tests
│
├── notebooks/                    ← (place .ipynb files here)
│
├── main.py                       ← ✅ Run this — full pipeline entry point
├── requirements.txt              ← Python dependencies
└── README.md                     ← You are here
```

---

## ⚙️ Setup

```bash
# 1. Clone / download the project
cd car_price_prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py
```

---

## 📊 Dataset

| Column | Type | Description |
|---|---|---|
| `Car_Name` | str | Model name of the vehicle |
| `Year` | int | Manufacturing year |
| `Selling_Price` | float | **Target** — resale price (Lakhs) |
| `Present_Price` | float | Current ex-showroom price (Lakhs) |
| `Driven_kms` | int | Total kilometres driven |
| `Fuel_Type` | str | Petrol / Diesel / CNG |
| `Selling_type` | str | Dealer / Individual |
| `Transmission` | str | Manual / Automatic |
| `Owner` | int | Number of previous owners |

---

## 🔧 Feature Engineering

| New Feature | Formula | Insight |
|---|---|---|
| `Car_Age` | 2026 − Year | Older cars depreciate more |
| `Price_Diff` | Present − Selling | Absolute value lost |
| `Depreciation_Rate` | Price_Diff / Present | Fraction of value lost |
| `Km_per_Year` | Driven_kms / Car_Age | Usage intensity per year |

---

## 🤖 Models Trained

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | ~1.07 | ~1.66 | ~0.881 |
| Random Forest | ~0.39 | ~0.67 | ~0.980 |
| **★ Gradient Boosting** | **~0.32** | **~0.59** | **~0.985** |

**Best model: Gradient Boosting — explains 98.5% of price variance.**

---

## 🔮 Predict a Car Price

```python
from src.predict import predict_price

predict_price(
    present_price = 9.85,   # Ex-showroom price in Lakhs
    driven_kms    = 40000,  # Total kms driven
    year          = 2021,   # Manufacturing year
    fuel_type     = "Petrol",
    seller_type   = "Dealer",
    transmission  = "Manual",
    owner         = 0,      # Number of previous owners
)
# ► Predicted Selling Price: ₹ 6.47 Lakhs
```

---

## 🧪 Run Tests

```bash
pytest tests/test_pipeline.py -v
```

---

## 📈 Key Insight

`Present_Price` is by far the most important feature (88% importance score), confirming that the current showroom price of a model is the strongest predictor of its resale value.
