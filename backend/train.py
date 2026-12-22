import json, time, copy
from pathlib import Path
import numpy as np, pandas as pd, torch, xgboost as xgb
from sklearn import metrics as M
from sklearn.linear_model import LogisticRegression
from common import *

ROOT = Path(__file__).parent; OUT = ROOT / "artifacts"; OUT.mkdir(exist_ok=True)
torch.manual_seed(42); np.random.seed(42); dev = "cuda"; EPOCHS = 50
raw = pd.read_csv(ROOT.parent / "data" / "all_stocks_5yr.csv", parse_dates=["date"])
quality = {"rows": len(raw), "tickers": raw.Name.nunique(), "missing": raw.isna().sum().sum(),
           "duplicates": raw.duplicated(["date","Name"]).sum()}
raw = raw.dropna().drop_duplicates(["date","Name"]).sort_values(["Name","date"])
df = pd.concat([add_features(g.copy()) for _, g in raw.groupby("Name")])
df = df.replace([np.inf,-np.inf], np.nan).dropna(subset=FEATURES).reset_index(drop=True)

d1, d2 = df.date.drop_duplicates().sort_values().quantile([0.70,0.85], interpolation="nearest")
full = df.groupby("Name").cumcount() >= SEQ-1
known = full & df.fwd.notna() & df.vol_fwd.notna()
tr, va, te = (np.flatnonzero(m.values) for m in (
    known & (df.fwd_date < d1), known & (df.date >= d1) & (df.fwd_date < d2), known & (df.date >= d2)))
y = (df.fwd > 0).astype("float32").values
vol = np.log(df.vol_fwd.values + 1e-4).astype("float32")
mean, std = df.iloc[tr][FEATURES].mean().values, df.iloc[tr][FEATURES].std().values
X = np.clip((df[FEATURES].values - mean) / std, -5, 5).astype("float32")
np.savez(OUT / "scaler.npz", mean=mean.astype(float), std=std.astype(float))
Xg = torch.tensor(X, device=dev); offs = torch.arange(-SEQ+1, 1, device=dev)

def infer(net, ids):
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(Xg[b[:, None] + offs]).cpu().numpy()
                               for b in torch.tensor(ids, device=dev).split(4096)])

def fit(cell, target, classify, name):
    net = Net(cell).to(dev); t = torch.tensor(target, device=dev); ids = torch.tensor(tr, device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss() if classify else torch.nn.MSELoss()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3 if not classify else 3e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, state, hist, t0 = -1e9, None, [], time.time()
    for ep in range(1, EPOCHS+1):
        net.train(); total = 0
        for b in ids[torch.randperm(len(ids), device=dev)].split(2048):
            loss = loss_fn(net(Xg[b[:, None] + offs]), t[b])
            opt.zero_grad(); loss.backward(); opt.step(); total += loss.item() * len(b)
        out = infer(net, va)
        val_loss = loss_fn(torch.tensor(out), torch.tensor(target[va])).item()
        score = M.roc_auc_score(target[va], out) if classify else M.r2_score(target[va], out)
        hist.append({"epoch": ep, "train_loss": total/len(tr), "val_loss": val_loss, "score": score})
        print(f"{name} epoch {ep}/{EPOCHS} train {total/len(tr):.4f} val {val_loss:.4f} score {score:.4f}")
        if score > best: best, state = score, copy.deepcopy(net.state_dict())
        sch.step()
    net.load_state_dict(state); torch.save(state, OUT / f"{name}.pt")
    return net, hist, time.time() - t0

def xgb_fit(cls, target, name, **kw):
    t0 = time.time()
    m = cls(device="cuda", n_estimators=1000, max_depth=4, learning_rate=0.02, subsample=0.8,
            colsample_bytree=0.8, early_stopping_rounds=100, **kw)
    m.fit(X[tr], target[tr], eval_set=[(X[va], target[va])], verbose=100)
    m.save_model(OUT / f"{name}.json")
    return m, time.time() - t0

probs, seconds, history = {}, {}, {}
t0 = time.time(); lr = LogisticRegression(C=0.1, max_iter=500).fit(X[tr], y[tr]); seconds["Logistic"] = time.time()-t0
probs["Logistic"] = [lr.predict_proba(X[i])[:,1] for i in (va, te)]
m, seconds["XGBoost"] = xgb_fit(xgb.XGBClassifier, y, "xgb", eval_metric="auc")
probs["XGBoost"] = [m.predict_proba(X[i])[:,1] for i in (va, te)]
for cell in ("LSTM", "GRU"):
    net, history[cell], seconds[cell] = fit(cell, y, True, cell.lower())
    probs[cell] = [torch.sigmoid(torch.tensor(infer(net, i))).numpy() for i in (va, te)]

models, roc = {}, {}
test = df.iloc[te][["date","fwd"]].copy()
dates = np.sort(test.date.unique())[::5]   # non-overlapping 5-day holds
curves = {}
for name, (pv, pt) in probs.items():
    th = max(np.quantile(pv, np.linspace(.1,.9,81)), key=lambda t: M.balanced_accuracy_score(y[va], pv > t))
    p = pt > th; yt = y[te]
    models[name] = {"val_auc": M.roc_auc_score(y[va], pv), "test_auc": M.roc_auc_score(yt, pt),
        "accuracy": M.accuracy_score(yt, p), "balanced_acc": M.balanced_accuracy_score(yt, p),
        "precision": M.precision_score(yt, p, zero_division=0), "recall": M.recall_score(yt, p),
        "f1": M.f1_score(yt, p), "mcc": M.matthews_corrcoef(yt, p), "seconds": seconds[name],
        "threshold": th, "confusion": M.confusion_matrix(yt, p).tolist()}
    f, t, _ = M.roc_curve(yt, pt); k = np.linspace(0, len(f)-1, 60).astype(int)
    roc[name] = np.interp(np.linspace(0,1,60), f, t).tolist()
    test["p"] = pt   # buy top 10% each period, 0.1% round-trip cost
    r = [g.nlargest(max(len(g)//10,1), "p").fwd.mean() - 0.001 for d, g in test.groupby("date") if d in dates]
    curves[name] = np.cumprod(1 + np.array(r)).tolist()
curves["Market average"] = np.cumprod([1 + g.fwd.mean() for d, g in test.groupby("date") if d in dates]).tolist()

# task 2: forecast next-5-day volatility (log scale)
vp = {"Naive (past 20 days)": np.log(df.vol20.values[te] + 1e-4)}
xv, _ = xgb_fit(xgb.XGBRegressor, vol, "xgb_vol"); vp["XGBoost"] = xv.predict(X[te])
net, history["Volatility LSTM"], _ = fit("LSTM", vol, False, "lstm_vol"); vp["LSTM"] = infer(net, te)
volatility = {k: {"r2": M.r2_score(vol[te], p), "mae": M.mean_absolute_error(vol[te], p)} for k, p in vp.items()}

win = max(models, key=lambda k: models[k]["val_auc"])
val_r2 = {"LSTM": max(h["score"] for h in history["Volatility LSTM"]), "XGBoost": M.r2_score(vol[va], xv.predict(X[va]))}
vwin = max(val_r2, key=val_r2.get)   # chosen on validation, never test
yearly = df.iloc[np.flatnonzero(known.values)].assign(u=lambda d: d.fwd > 0).groupby(lambda i: df.date[i].year).u.mean()
json.dump({"quality": quality, "split": {"train": len(tr), "validation": len(va), "test": len(te)},
    "up_share": {str(k): v for k, v in yearly.items()}, "baseline": max(y[te].mean(), 1-y[te].mean()),
    "models": models, "winner": win, "roc": roc, "history": history, "backtest": curves,
    "volatility": volatility, "vol_winner": vwin, "features": FEATURES},
    open(OUT / "results.json","w"), default=float)
print("Done. Direction:", win, models[win], "\nVolatility:", volatility)
