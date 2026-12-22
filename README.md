# Stock-Market Trend Analysis
Predicts 5-day direction and volatility of S&P 500 stocks (PyTorch, XGBoost, FastAPI, Next.js).

## Setup
1. Put [all_stocks_5yr.csv](https://www.kaggle.com/datasets/camnugent/sandp500) in `data/`.
2. `pip install torch --index-url https://download.pytorch.org/whl/cu126`
3. `pip install -r backend/requirements.txt`
4. `python backend/train.py` (needs an NVIDIA GPU)
5. `cd backend && uvicorn main:app --port 8000`
6. In a second terminal: `cd frontend && npm install && npm run dev`

## Results (test set)
- Volatility: LSTM R² 0.219, XGBoost 0.173, naive -0.073
- Direction: no better than chance (XGBoost AUC 0.486)
