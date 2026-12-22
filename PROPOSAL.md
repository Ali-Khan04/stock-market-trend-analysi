# Project proposal: Stock-Market Trend Analysis (topic 15)
**Problem.** Investors and analysts want an early signal of short-term direction. We test whether 5-day direction can be classified from past price and volume.
**Dataset.** S&P 500 Stock Data (camnugent), https://www.kaggle.com/datasets/camnugent/sandp500. Licence: copy from the Kaggle page. Date accessed: ______.
**Size and features.** About 619,040 rows, 505 companies, 2013-2018. Raw columns: date, open, high, low, close, volume, Name. 11 engineered features (returns, volatility, moving-average ratios, RSI, MACD, volume ratio, daily range).
**Target.** Binary: close is higher after 5 trading days (classification).
**Data quality.** See data_quality in results.json after training. Known limits: only companies in the index at collection time (survivorship bias), one mostly rising market period, no news or fundamentals, overlapping labels, dividends not accounted for.
**Algorithms.** LSTM: learns patterns over a 30-day sequence. XGBoost: strong on tabular features, fast, feature importances.
**Leakage control.** Date-based 70/15/15 split, labels not crossing split boundaries, scaler fitted on training data only, model and threshold chosen on validation.
**Evaluation.** ROC-AUC, balanced accuracy, precision, recall, F1, MCC, confusion matrix, majority-class baseline. A false "up" can lose money, so precision matters most; a false "down" misses an opportunity.
**Stakeholders and boundary.** Students and analysts; decision support only, no automated trading.
