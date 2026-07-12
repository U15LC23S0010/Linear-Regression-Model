# House Price Prediction — Linear Regression

A complete end-to-end supervised machine learning project that predicts house prices
using **Python**, **scikit-learn**, **pandas**, **NumPy**, **matplotlib**, and **seaborn**.

---

## Project Structure

```
Linear Regression Model/
├── house_price_dataset.py          # Synthetic dataset generator
├── linear_regression_house_prices.py  # Full ML pipeline (main script)
├── house_prices.csv                # Generated dataset (1 000 rows)
├── requirements.txt                # Python dependencies
├── eda_distributions.png           # Feature distribution histograms
├── correlation_heatmap.png         # Pearson correlation matrix
├── price_vs_area.png               # Price vs Area scatter plot
├── actual_vs_predicted.png         # Actual vs Predicted + Residual histogram
├── residuals_vs_fitted.png         # Residuals vs Fitted values
├── feature_importance.png          # Linear regression coefficients bar chart
└── dashboard.png                   # All-in-one summary dashboard
```

---

## Dataset Features

| Feature        | Type        | Description                              |
|----------------|-------------|------------------------------------------|
| `area`         | Numeric     | House area in square feet (500–5000)     |
| `bedrooms`     | Numeric     | Number of bedrooms (1–6)                 |
| `bathrooms`    | Numeric     | Number of bathrooms (1–5)                |
| `age`          | Numeric     | Age of house in years (0–50)             |
| `garage`       | Numeric     | Number of garage spaces (0–3)            |
| `location`     | Categorical | Urban / Suburban / Rural                 |
| `condition`    | Ordinal     | Poor / Fair / Good / Excellent           |
| `price`        | Target      | House price in USD                       |

---

## Pipeline Steps

1. **Data Generation** — synthetic but realistic 1 000-row dataset with ~3–5 % missing values
2. **Missing Value Imputation** — median fill for all numeric columns
3. **Feature Engineering** — ordinal encoding for `condition`, one-hot encoding for `location`
4. **Correlation Analysis** — Pearson heatmap to understand feature relationships
5. **Feature Scaling** — `StandardScaler` applied to all numeric features
6. **Train/Test Split** — 80 % train / 20 % test (stratified by random seed)
7. **Model Training** — `sklearn.linear_model.LinearRegression`
8. **Evaluation Metrics** — MSE, RMSE, MAE, R²
9. **Visualisation** — 7 publication-quality charts saved as PNG files

---

## Installation & Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the dataset
python house_price_dataset.py

# 3. Train the model and produce all charts
python linear_regression_house_prices.py
```

---

## Evaluation Metrics (Typical Results)

| Metric | Value |
|--------|-------|
| **R²** | ~0.87 – 0.91 |
| **RMSE** | ~$45 000 – $65 000 |
| **MAE** | ~$33 000 – $50 000 |

> Results vary slightly due to stochastic noise added to the synthetic data.

---

## Visualisations

| File | Description |
|------|-------------|
| `eda_distributions.png` | Histograms for every feature |
| `correlation_heatmap.png` | Pearson r matrix — reveals multicollinearity |
| `price_vs_area.png` | Scatter coloured by house condition |
| `actual_vs_predicted.png` | Scatter of true vs predicted + residual distribution |
| `residuals_vs_fitted.png` | Residuals vs fitted — checks homoscedasticity |
| `feature_importance.png` | Model coefficient magnitudes per feature |
| `dashboard.png` | All-in-one 6-panel summary dashboard |

---

## Concepts Demonstrated

- **Supervised Learning** — regression on labelled data
- **Exploratory Data Analysis (EDA)** — distributions, outliers, correlations
- **Preprocessing** — imputation, encoding, scaling
- **Multiple Linear Regression** — `y = Xβ + ε`
- **Model Evaluation** — MSE/RMSE/MAE/R²
- **Residual Diagnostics** — checking normality & homoscedasticity
- **Feature Importance** — interpreting coefficients

---

## Mathematical Background

The model minimises the **Ordinary Least Squares (OLS)** objective:

$$\hat{\beta} = \arg\min_{\beta} \| y - X\beta \|_2^2 = (X^T X)^{-1} X^T y$$

**Key evaluation metrics:**

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 \qquad
  \text{RMSE} = \sqrt{\text{MSE}} \qquad
  R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}$$
