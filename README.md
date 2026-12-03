# Modelling Sri Lankan Exchange Rate Movements Using a Random Walk

An empirical and theoretical stochastic process analysis of USD/LKR exchange rate dynamics using Central Bank of Sri Lanka (CBSL) data.

## Project Overview
- **Objective:** Assess how well Random Walk models (with and without drift) describe USD/LKR exchange rate movements, including structural breaks during the 2022 Sri Lankan economic crisis.
- **Methodology:** Data cleaning, mid-rate calculation, stationarity testing (Augmented Dickey-Fuller), autocorrelation & dependence diagnostics (ACF, Ljung–Box tests), volatility clustering analysis, and out-of-sample forecasting (MAE & RMSE).
- **Tools:** Python (`pandas`, `numpy`, `statsmodels`, `scipy`)

## Repository Contents
- `random_walk_analysis.py` – Python script for data cleaning, statistical tests, and random walk forecasting.
- `USDLKR_cleaned_midrate.csv` – Cleaned CBSL USD/LKR buy, sell, and mid-rate dataset.
- `model_results.csv` – Summary table of statistical test statistics and forecast accuracy metrics.
