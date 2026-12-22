# Proposal (revised): Which decisions can price and volume history support?
Topic 15, Stock-Market Trend Analysis.

**Problem and stakeholders.** Retail investors and risk analysts decide what to buy and what to watch. We test which of these decisions daily price and volume can support. Decision support only, no automated trading.
**Dataset.** S&P 500 Stock Data, C. Nugent, https://www.kaggle.com/datasets/camnugent/sandp500. Licence: [copy from the Kaggle page]. Accessed: 22 December 2026.
**Size.** About 619,040 rows, 505 companies, Feb 2013 to Feb 2018. Columns: date, open, high, low, close, volume, Name. Recent Yahoo Finance data is used only as an out-of-time check.
**Features.** 11 price/volume indicators, their same-day ranks, and 1/5/22-day volatility.
**Tasks (5 trading days).** (1) up/down; (2) beats the median stock; (3) top 20% volatility flag; (4) volatility regression.
**Algorithms.** (1) Logistic Regression, XGBoost, LSTM, GRU. (2)-(3) Logistic Regression, XGBoost. (4) Past-20-day, EWMA, HAR, XGBoost, LSTM.
**Data quality and limits.** Missing and duplicate counts are reported by train.py. Survivorship bias, one market period, dividend adjustment unverified, no news, overlapping labels, cross-correlated stocks.
**Leakage control.** Date-ordered 70/15/15 split with label purging; scaling fitted on training; all selection on validation.
**Evaluation.** ROC-AUC, R2, MAE, expected cost; 95% intervals from a block bootstrap over dates.
**Error costs.** For the risk flag, a missed risky stock is assumed 5 times as costly as a false alarm (an assumption).
**Analysis.** SHAP, permutation importance, errors by year and volatility level.
