# Stock-market models: regression and classification on S&P 500 data
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, roc_auc_score
from xgboost import XGBRegressor, XGBClassifier
import torch
from torch import nn

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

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
df["up"] = (df.groupby("Name")["close"].shift(-5) > df["close"]).astype(int)
df = df.dropna().reset_index(drop=True)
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

# 6. LSTM and GRU need the last 30 days of each stock, not just one day
DAYS = 30
scaled = scaler.transform(df[features]).astype("float32")

def make_sequences(part):
    """For every row, collect that day and the 29 days before it (same stock)."""
    first_row = df.groupby("Name").cumcount()
    rows = part.index[first_row[part.index] >= DAYS - 1]
    windows = np.stack([scaled[i - DAYS + 1 : i + 1] for i in rows])
    return torch.tensor(windows), rows

class RecurrentNetwork(nn.Module):
    def __init__(self, layer):               # layer is nn.LSTM or nn.GRU
        super().__init__()
        self.memory = layer(input_size=len(features), hidden_size=64, num_layers=2, batch_first=True)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        all_days, _ = self.memory(x)
        return self.output(all_days[:, -1]).squeeze(1)   # use the last day

train_seq, train_rows = make_sequences(train)
test_seq, test_rows = make_sequences(test)

def train_network(layer, target, loss_function, epochs=5):
    model = RecurrentNetwork(layer).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    y = torch.tensor(target, dtype=torch.float32)
    for epoch in range(epochs):
        order = torch.randperm(len(y))
        for batch in order.split(2048):
            loss = loss_function(model(train_seq[batch].to(device)), y[batch].to(device))
            optimizer.zero_grad()
            loss.backward()          # backpropagation
            optimizer.step()         # update the weights
        print("  epoch", epoch + 1, "loss", round(loss.item(), 4))
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(b.to(device)).cpu().numpy() for b in test_seq.split(4096)])

# 7. REGRESSION: predict next week's volatility (a number)
y_train = np.log(train["next_vol"] + 0.0001)
y_test = np.log(test["next_vol"] + 0.0001)
regression = {}

for name, model in [("Linear regression", LinearRegression()),
                    ("Decision tree", DecisionTreeRegressor(max_depth=6)),
                    ("Neural network", MLPRegressor(hidden_layer_sizes=(32, 16), early_stopping=True, max_iter=30, random_state=42)),
                    ("XGBoost", XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.03))]:
    model.fit(X_train, y_train)
    regression[name] = r2_score(y_test, model.predict(X_test))

for name, layer in [("LSTM", nn.LSTM), ("GRU", nn.GRU)]:
    print("Training", name, "(regression)")
    average = y_train[train_rows].mean()
    guess = train_network(layer, (y_train[train_rows] - average).values, nn.MSELoss())
    regression[name] = r2_score(y_test[test_rows], guess + average)

# 8. CLASSIFICATION: yes/no questions
def classify(question):
    scores = {}
    for name, model in [("Logistic regression", LogisticRegression()),
                        ("Decision tree", DecisionTreeClassifier(max_depth=6)),
                        ("Neural network", MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True, max_iter=30, random_state=42)),
                        ("XGBoost", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03))]:
        model.fit(X_train, train[question])
        chance = model.predict_proba(X_test)[:, 1]
        scores[name] = roc_auc_score(test[question], chance)

    for name, layer in [("LSTM", nn.LSTM), ("GRU", nn.GRU)]:
        print("Training", name, "for", question)
        guess = train_network(layer, train[question][train_rows].values, nn.BCEWithLogitsLoss())
        scores[name] = roc_auc_score(test[question][test_rows], guess)
    return scores

risk = classify("risky")
direction = classify("up")

# 9. Show the results
print("\nVOLATILITY - regression (R2, higher is better)")
print(pd.Series(regression).round(3).to_string())
print("\nRISK FLAG - classification (AUC, 0.5 = guessing)")
print(pd.Series(risk).round(3).to_string())
print("\nUP OR DOWN - classification (AUC, 0.5 = guessing)")
print(pd.Series(direction).round(3).to_string())