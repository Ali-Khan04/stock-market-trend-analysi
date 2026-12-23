# Simple version: linear/logistic regression, decision tree and a small neural network
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, roc_auc_score

# 1. Load the data
df = pd.read_csv("data/all_stocks_5yr.csv", parse_dates=["date"])
df = df.dropna().sort_values(["Name", "date"])

# 2. Make the features (only past information)
df["daily_return"] = df.groupby("Name")["close"].pct_change()
returns = df.groupby("Name")["daily_return"]
df["vol_1"] = df["daily_return"].abs()
df["vol_5"] = returns.transform(lambda r: r.rolling(5).std())
df["vol_22"] = returns.transform(lambda r: r.rolling(22).std())
df["day_range"] = (df["high"] - df["low"]) / df["close"]
features = ["vol_1", "vol_5", "vol_22", "day_range"]

# 3. Make the targets (the NEXT 5 days)
df["next_vol"] = returns.transform(lambda r: r.rolling(5).std().shift(-5))
df["label_date"] = df.groupby("Name")["date"].shift(-5)
df = df.dropna()
limit = df.groupby("date")["next_vol"].transform(lambda v: v.quantile(0.8))
df["risky"] = (df["next_vol"] >= limit).astype(int)

# 4. Split by date: first 70% train, last 15% test
dates = np.sort(df["date"].unique())
train = df[df["label_date"] < dates[int(len(dates) * 0.70)]]
test = df[df["date"] >= dates[int(len(dates) * 0.85)]]

# 5. Scale the features using training data only
scaler = StandardScaler().fit(train[features])
X_train = scaler.transform(train[features])
X_test = scaler.transform(test[features])

# 6. Regression: predict next week's volatility (a number)
y_train = np.log(train["next_vol"] + 0.0001)
y_test = np.log(test["next_vol"] + 0.0001)
print("\nVOLATILITY (R2, higher is better)")
for name, model in [("Linear regression", LinearRegression()),
                    ("Decision tree", DecisionTreeRegressor(max_depth=6)),
                    ("Neural network", MLPRegressor((32, 16), early_stopping=True, max_iter=30, random_state=42))]:
    model.fit(X_train, y_train)
    print(name, round(r2_score(y_test, model.predict(X_test)), 3))

# 7. Classification: will the stock be in the riskiest 20%? (yes / no)
print("\nRISK FLAG (AUC, 0.5 = guessing)")
for name, model in [("Logistic regression", LogisticRegression()),
                    ("Decision tree", DecisionTreeClassifier(max_depth=6)),
                    ("Neural network", MLPClassifier((32, 16), early_stopping=True, max_iter=30, random_state=42))]:
    model.fit(X_train, train["risky"])
    chance = model.predict_proba(X_test)[:, 1]
    print(name, round(roc_auc_score(test["risky"], chance), 3))