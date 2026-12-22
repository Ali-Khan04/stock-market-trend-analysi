import json
from pathlib import Path
import numpy as np, pandas as pd, torch, xgboost as xgb, yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from common import *

OUT = Path(__file__).parent / "artifacts"
results = json.load(open(OUT / "results.json")); s = np.load(OUT / "scaler.npz")
def rnn(cell, name):
    n = Net(cell); n.load_state_dict(torch.load(OUT / f"{name}.pt", map_location="cpu")); return n.eval()
def boost(cls, name):
    m = cls(); m.load_model(OUT / f"{name}.json"); m.set_params(device="cpu"); return m
lstm, gru, lstm_vol = rnn("LSTM","lstm"), rnn("GRU","gru"), rnn("LSTM","lstm_vol")
clf, reg = boost(xgb.XGBClassifier,"xgb"), boost(xgb.XGBRegressor,"xgb_vol")

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])

@app.get("/api/results")
def get_results(): return results

@app.get("/api/study")
def study(): return json.load(open(OUT / "study.json"))

@app.get("/api/live/{ticker}")
def live(ticker: str):
    symbol = ticker.strip().upper().replace(".", "-")
    h = yf.Ticker(symbol).history(period="1y", auto_adjust=True)
    if len(h) < 100: raise HTTPException(404, "No price data")
    h = h.reset_index(); h.columns = [c.lower() for c in h.columns]
    h = h[h.date.dt.date < pd.Timestamp.now(tz="America/New_York").date()].copy()
    g = add_features(h).dropna(subset=FEATURES)
    x = np.clip((g[FEATURES].values[-SEQ:] - s["mean"]) / s["std"], -5, 5).astype("float32")[None]
    t = torch.tensor(x)
    with torch.no_grad():
        p = {"LSTM": torch.sigmoid(lstm(t)).item(), "GRU": torch.sigmoid(gru(t)).item()}
        v = {"LSTM": lstm_vol(t).item()}
    p["XGBoost"] = float(clf.predict_proba(x[:,-1])[0,1]); v["XGBoost"] = float(reg.predict(x[:,-1])[0])
    return {"ticker": symbol, "as_of": str(g.date.iloc[-1].date()), "close": g.close.tail(90).tolist(),
        "direction": {k: {"score": q, "call": "Up" if q > results["models"][k]["threshold"] else "Down"} for k, q in p.items()},
        "volatility": {k: float(np.exp(q) - 1e-4) * 100 for k, q in v.items()},
        "recent_volatility": float(g.vol20.iloc[-1]) * 100}

from analyser import router
app.include_router(router)
