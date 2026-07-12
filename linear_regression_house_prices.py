"""
house_prices_prediction.py
-----------------------------------
End-to-end Random Forest pipeline for house price prediction.

Steps:
  1. Load & inspect the dataset
  2. Handle missing values
  3. Feature engineering (one-hot encoding, ordinal encoding)
  4. Train / test split
  5. Feature scaling (StandardScaler)
  6. Train a Random Forest model
  7. Evaluate: MSE, RMSE, MAE, R²
  8. Display Sample Predictions
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble        import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (mean_squared_error,
                                     mean_absolute_error,
                                     r2_score)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load dataset
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("   House Price Prediction --- Random Forest Regressor")
print("=" * 65)

# ── Robust CSV loading ───────────────────────────────────────────────────────
# Resolve the CSV path relative to THIS script file, so the script works
# regardless of the working directory from which it is launched.
CSV_PATH = Path(__file__).parent / "house_prices.csv"

EXPECTED_COLS = {"area", "bedrooms", "bathrooms", "age", "garage",
                 "location", "condition", "price"}

DTYPE_MAP = {
    "area":      "float64",
    "bedrooms":  "float64",
    "bathrooms": "float64",
    "age":       "float64",
    "garage":    "float64",
    "location":  "str",
    "condition": "str",
    "price":     "int64",
}

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"[ERROR] Dataset not found at: {CSV_PATH}\n"
        "Run 'house_price_dataset.py' first to generate it."
    )

df = pd.read_csv(
    CSV_PATH,
    encoding="utf-8",      # explicit encoding for cross-platform safety
    dtype=DTYPE_MAP,       # enforce types on load (avoids silent type issues)
    na_values=["", " "],   # treat blank cells as NaN
    skipinitialspace=True, # strip accidental leading spaces
)

# ── Post-load validation ─────────────────────────────────────────────────────
missing_cols = EXPECTED_COLS - set(df.columns)
if missing_cols:
    raise ValueError(f"[ERROR] CSV is missing expected columns: {missing_cols}")

print(f"\n[OK] Loaded: {CSV_PATH.name}")
print(f"Dataset shape : {df.shape}")
print(f"Columns       : {list(df.columns)}")
print(f"\nBasic stats:\n{df.describe().round(2)}")
print(f"\nMissing values before imputation:\n{df.isnull().sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  Handle missing values
# ─────────────────────────────────────────────────────────────────────────────
numeric_cols = ["area", "bedrooms", "bathrooms", "age", "garage"]

for col in numeric_cols:
    median_val = df[col].median()
    missing    = df[col].isnull().sum()
    if missing:
        # Use assignment instead of deprecated inplace=True
        df[col] = df[col].fillna(median_val)
        print(f"   Filled {missing:>3} NaNs in '{col}' with median ({median_val:.1f})")

print(f"\nMissing after imputation: {df.isnull().sum().sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

# Ordinal encode 'condition'
condition_order = {"Poor": 1, "Fair": 2, "Good": 3, "Excellent": 4}
df["condition_enc"] = df["condition"].map(condition_order)

# One-hot encode 'location'  (drop_first to avoid multicollinearity)
df = pd.get_dummies(df, columns=["location"], drop_first=True, dtype=int)

# Drop original categorical column
df.drop(columns=["condition"], inplace=True)

feature_cols = [c for c in df.columns if c != "price"]
print(f"\nFinal features: {feature_cols}")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  Train / test split
# ─────────────────────────────────────────────────────────────────────────────
X = df[feature_cols].values
y = df["price"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\nTrain size : {X_train.shape[0]}  |  Test size : {X_test.shape[0]}")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  Feature scaling
# ─────────────────────────────────────────────────────────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)
print("Features scaled with StandardScaler")

# ─────────────────────────────────────────────────────────────────────────────
# 6.  Train Random Forest Regressor
# ─────────────────────────────────────────────────────────────────────────────
print("\nTraining Random Forest Regressor...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Random Forest model trained successfully")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Evaluation metrics
# ─────────────────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print("\n" + "=" * 45)
print("  Model Evaluation Metrics")
print("=" * 45)
print(f"  MSE   : Rs.{mse:>18,.2f}")
print(f"  RMSE  : Rs.{rmse:>18,.2f}")
print(f"  MAE   : Rs.{mae:>18,.2f}")
print(f"  R²    : {r2:>19.4f}")
print("=" * 45)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Sample predictions
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  Sample Predictions (first 10 test samples)")
print("=" * 55)
print(f"  {'#':>2}  {'Actual':>12}  {'Predicted':>12}  {'Error':>12}")
print("  " + "-" * 47)
for i, (a, p) in enumerate(zip(y_test[:10], y_pred[:10])):
    err = p - a
    print(f"  {i+1:>2}  Rs.{a:>11,.0f}  Rs.{p:>11,.0f}  Rs.{err:>+11,.0f}")

print("\nAll done! Predictions ready.")
