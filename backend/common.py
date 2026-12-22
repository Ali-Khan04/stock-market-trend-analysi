import numpy as np, pandas as pd, torch.nn as nn

SEQ, HORIZON = 30, 5
FEATURES = ["ret1","ret5","ret10","ret20","vol20","sma10","sma50","rsi14","macd","vol_ratio","range"]

def add_features(g):
    c = g.close
    r = c.pct_change()
    for n in (1,5,10,20): g[f"ret{n}"] = c.pct_change(n)
    g["vol20"] = r.rolling(20).std()
    for n in (10,50): g[f"sma{n}"] = c / c.rolling(n).mean() - 1
    d = c.diff()
    up, down = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
    g["rsi14"] = up / (up + down)
    g["macd"] = (c.ewm(span=12).mean() - c.ewm(span=26).mean()) / c
    g["vol_ratio"] = g.volume / g.volume.rolling(20).mean()
    g["range"] = (g.high - g.low) / c
    g["fwd"] = c.shift(-HORIZON) / c - 1          # target only, never a feature
    g["fwd_date"] = g.date.shift(-HORIZON)
    g["vol_fwd"] = r.rolling(HORIZON).std().shift(-HORIZON)   # second target
    return g

class Net(nn.Module):
    def __init__(self, cell="LSTM"):
        super().__init__()
        self.rnn = getattr(nn, cell)(len(FEATURES), 64, 2, batch_first=True, dropout=0.3)
        self.head = nn.Linear(64, 1)
    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1]).squeeze(-1)
