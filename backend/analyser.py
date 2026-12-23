import pandas as pd, yfinance as yf
from fastapi import APIRouter, HTTPException

router = APIRouter()

@router.get("/api/search")
def search(q: str):
    quotes = yf.Search(q, max_results=8).quotes
    return [{"symbol": x["symbol"], "name": x.get("shortname") or x.get("longname") or x["symbol"]}
            for x in quotes if x.get("quoteType") in ("EQUITY", "ETF")]

@router.get("/api/history/{ticker}")
def history(ticker: str):
    h = yf.Ticker(ticker.upper()).history(period="2y", auto_adjust=True).dropna(subset=["Close"])
    if len(h) < 60: raise HTTPException(404, "No price data")
    c = h.Close; d = c.diff()
    up, down = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
    out = pd.DataFrame({"date": h.index.strftime("%Y-%m-%d"), "close": c.values, "volume": h.Volume.values,
        "sma20": c.rolling(20).mean().values, "sma50": c.rolling(50).mean().values,
        "rsi": (100 * up / (up + down)).values})
    return out.astype(object).where(out.notna(), None).to_dict("records")
