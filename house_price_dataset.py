"""
house_price_dataset.py
----------------------
Generates a synthetic but realistic house pricing dataset with features:
  - area (sq ft), bedrooms, bathrooms, age, garage, location, condition
  
Saves the dataset to 'house_prices.csv' in the same directory.
"""

import numpy as np
import pandas as pd

# ── reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)
N = 1000  # number of samples

# ── categorical options ───────────────────────────────────────────────────────
locations  = ["Urban", "Suburban", "Rural"]
conditions = ["Excellent", "Good", "Fair", "Poor"]

loc_weights  = [0.40, 0.45, 0.15]   # realistic distribution
cond_weights = [0.20, 0.50, 0.20, 0.10]

# ── raw feature generation ────────────────────────────────────────────────────
area      = np.random.randint(500, 5001, N)                      # sq ft
bedrooms  = np.random.randint(1, 7, N)
bathrooms = np.clip(bedrooms - np.random.randint(0, 2, N), 1, 5)
age       = np.random.randint(0, 51, N)                          # years old
garage    = np.random.randint(0, 4, N)                           # garage spaces
location  = np.random.choice(locations,  N, p=loc_weights)
condition = np.random.choice(conditions, N, p=cond_weights)

# ── location & condition multipliers ─────────────────────────────────────────
loc_mult  = {"Urban": 1.40, "Suburban": 1.10, "Rural": 0.80}
cond_mult = {"Excellent": 1.20, "Good": 1.00, "Fair": 0.85, "Poor": 0.70}

loc_vals  = np.array([loc_mult[l]  for l in location])
cond_vals = np.array([cond_mult[c] for c in condition])

# ── price formula (realistic non-linear-ish base) ─────────────────────────────
base_price = (
    120 * area
    + 8_000  * bedrooms
    + 12_000 * bathrooms
    - 1_500  * age
    + 6_000  * garage
    + 20_000
)
price = base_price * loc_vals * cond_vals

# add ~8 % gaussian noise
noise = np.random.normal(0, 0.08, N)
price = price * (1 + noise)
price = np.clip(price, 30_000, None).astype(int)   # floor at $30k

# ── introduce realistic missing values (~3-5 %) ───────────────────────────────
def sprinkle_nans(arr, frac=0.04):
    idx = np.random.choice(len(arr), int(len(arr) * frac), replace=False)
    arr = arr.astype(float)
    arr[idx] = np.nan
    return arr

area_s      = sprinkle_nans(area.copy(),      frac=0.03)
bedrooms_s  = sprinkle_nans(bedrooms.copy(),  frac=0.04)
bathrooms_s = sprinkle_nans(bathrooms.copy(), frac=0.03)
age_s       = sprinkle_nans(age.copy(),       frac=0.05)
garage_s    = sprinkle_nans(garage.copy(),    frac=0.04)

# ── assemble DataFrame ────────────────────────────────────────────────────────
df = pd.DataFrame({
    "area":      area_s,
    "bedrooms":  bedrooms_s,
    "bathrooms": bathrooms_s,
    "age":       age_s,
    "garage":    garage_s,
    "location":  location,
    "condition": condition,
    "price":     price,
})

df.to_csv("house_prices.csv", index=False)
print(f"Dataset saved -> house_prices.csv  ({N} rows)")
print(df.head())
print(f"\nMissing values:\n{df.isnull().sum()}")
