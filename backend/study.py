"""Run after train.py. Which decisions can price/volume history support?"""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch, xgboost as xgb, yfinance as yf
from sklearn import metrics as M
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from common import *

ROOT = Path(__file__).parent; OUT = ROOT/"artifacts"; rng = np.random.default_rng(42)
S = np.load(OUT/"scaler.npz"); H = ["har1","har5","har22"]; lg = lambda v: np.log(v + 1e-4)
FN_COST, FP_COST = 5, 1   # assumption: a missed risky stock hurts 5x a false alarm

def frame(raw):
    raw = raw.dropna().drop_duplicates(["date","Name"]).sort_values(["Name","date"])
    parts = []
    for _, g in raw.groupby("Name"):
        g = add_features(g.copy()); r = g.close.pct_change()
        for n, c in zip((1,5,22), H): g[c] = lg(np.sqrt((r**2).rolling(n).mean()))
        g["ewma"] = lg(np.sqrt((r**2).ewm(alpha=0.06).mean()))
        parts.append(g)
    d = pd.concat(parts).replace([np.inf,-np.inf], np.nan).dropna(subset=FEATURES+H).reset_index(drop=True)
    day = d.groupby("date")
    d[[f+"_rank" for f in FEATURES]] = day[FEATURES].rank(pct=True)   # same-day information only
    d["beat"] = (d.fwd > day.fwd.transform("median")).astype(int)
    d["risky"] = (d.vol_fwd >= day.vol_fwd.transform("quantile", 0.8)).astype(int)
    d["vol"] = lg(d.vol_fwd); d["past"] = lg(d.vol20)
    d["full"] = (d.groupby("Name").cumcount() >= SEQ-1) & d.fwd.notna() & d.vol_fwd.notna()
    return d

df = frame(pd.read_csv(ROOT.parent/"data"/"all_stocks_5yr.csv", parse_dates=["date"]))
d1, d2 = df.date.drop_duplicates().sort_values().quantile([0.70,0.85], interpolation="nearest")
tr = df[df.full & (df.fwd_date < d1)]
va = df[df.full & (df.date >= d1) & (df.fwd_date < d2)]
te = df[df.full & (df.date >= d2)]
RANK = FEATURES + [f+"_rank" for f in FEATURES]; RISK = RANK + H

def std_x(d): return np.clip((d[FEATURES].values - S["mean"]) / S["std"], -5, 5).astype("float32")
def seq_predict(name, cell, data, part):
    net = Net(cell); net.load_state_dict(torch.load(OUT/f"{name}.pt", map_location="cpu")); net.cuda().eval()
    X = torch.tensor(std_x(data), device="cuda"); off = torch.arange(-SEQ+1, 1, device="cuda")
    with torch.no_grad():
        return np.concatenate([net(X[b[:,None]+off]).cpu().numpy() for b in torch.tensor(part.index.values, device="cuda").split(4096)])
def saved(cls, name):
    m = cls(); m.load_model(OUT/f"{name}.json"); m.set_params(device="cpu"); return m

# volatility models
def linear(cols):
    A = lambda d: np.c_[np.ones(len(d)), d[cols].values]
    w = np.linalg.lstsq(A(tr), tr.vol.values, rcond=None)[0]
    return lambda data, part: A(part) @ w
xv = saved(xgb.XGBRegressor, "xgb_vol")
vol_models = {"Past 20 days (raw)": lambda data, p: p.past.values, "EWMA (calibrated)": linear(["ewma"]),
    "HAR": linear(H), "XGBoost": lambda data, p: xv.predict(std_x(p)),
    "LSTM": lambda data, p: seq_predict("lstm_vol", "LSTM", data, p)}

# new classification tasks
def booster(cols, target):
    m = xgb.XGBClassifier(n_estimators=800, max_depth=4, learning_rate=0.02, subsample=0.8, colsample_bytree=0.8,
                          early_stopping_rounds=60, eval_metric="auc", device="cpu")
    return m.fit(tr[cols], tr[target], eval_set=[(va[cols], va[target])], verbose=False)
fitted, tasks = {}, {}
for target, cols in (("beat", RANK), ("risky", RISK)):
    ms = {"Logistic": LogisticRegression(C=0.1, max_iter=1000).fit(tr[cols], tr[target]), "XGBoost": booster(cols, target)}
    fitted[target] = (ms, cols)
    tasks[target] = {k: (lambda m, c: lambda p: m.predict_proba(p[c])[:,1])(m, cols) for k, m in ms.items()}
tasks["risky"]["Past volatility only"] = lambda p: p.groupby("date").vol20.rank(pct=True).values

def boot(part, metric, n=500, block=5):
    """Moving-block bootstrap over dates: keeps same-day and overlapping-label dependence."""
    groups = list(part.reset_index(drop=True).groupby("date").indices.values())
    k = int(np.ceil(len(groups)/block)); out = []
    local = np.random.default_rng(42)
    for _ in range(n):
        starts = local.integers(0, len(groups)-block+1, k)
        ids = np.concatenate([groups[j] for s in starts for j in range(s, s+block)])
        out.append(metric(ids))
    return np.percentile(out, [2.5, 97.5])
ci = lambda a: f"{a[0]:.3f} to {a[1]:.3f}"

tables, findings = {}, []
val_pred = {k: f(df, va) for k, f in vol_models.items()}
test_pred = {k: f(df, te) for k, f in vol_models.items()}
r2 = lambda part, p: lambda i: M.r2_score(part.vol.values[i], p[i])
tables["Volatility forecast (R2, log scale)"] = {k: {"validation": M.r2_score(va.vol, val_pred[k]),
    "test": M.r2_score(te.vol, test_pred[k]), "test 95% CI": ci(boot(te, r2(te, test_pred[k]))),
    "test MAE": M.mean_absolute_error(te.vol, test_pred[k])} for k in vol_models}
# recommendation decided on validation: complex model must clearly beat HAR
best = max(("XGBoost","LSTM"), key=lambda k: M.r2_score(va.vol, val_pred[k]))
diff = boot(va, lambda i: r2(va, val_pred[best])(i) - r2(va, val_pred["HAR"])(i))
rec = best if diff[0] > 0 else "HAR"
findings.append(f"Volatility: {best} minus HAR on validation R2 has 95% CI {ci(diff)}, so {rec} is recommended.")

for target, title in (("beat","Beats the median stock"), ("risky","Top 20% volatility flag")):
    rows, scores = {}, {}
    for k, f in tasks[target].items():
        pv, pt = f(va), f(te); scores[k] = M.roc_auc_score(va[target], pv)
        row = {"validation AUC": scores[k], "test AUC": M.roc_auc_score(te[target], pt),
               "test 95% CI": ci(boot(te, lambda i: M.roc_auc_score(te[target].values[i], pt[i])))}
        if target == "risky":
            cost = lambda y, p: (FN_COST*((y==1)&~p).sum() + FP_COST*((y==0)&p).sum()) / len(y)
            th = min(np.quantile(pv, np.linspace(0,1,201)), key=lambda t: cost(va[target].values, pv > t))
            flag = pt > th
            row.update({"recall": M.recall_score(te[target], flag), "precision": M.precision_score(te[target], flag, zero_division=0),
                        "cost per row": cost(te[target].values, flag), "cost if flag all": cost(te[target].values, np.ones(len(te), bool)),
                        "cost if flag none": cost(te[target].values, np.zeros(len(te), bool))})
        rows[k] = row
    tables[title] = rows
    win = max(scores, key=scores.get)
    findings.append(f"{title}: {win} chosen on validation, test AUC {rows[win]['test AUC']:.3f} (95% CI {rows[win]['test 95% CI']}).")

old = {"XGBoost": saved(xgb.XGBClassifier,"xgb").predict_proba(std_x(te))[:,1],
       "LSTM": seq_predict("lstm","LSTM",df,te), "GRU": seq_predict("gru","GRU",df,te)}
up = (te.fwd > 0).astype(int).values
tables["Original up/down task"] = {k: {"test AUC": M.roc_auc_score(up, p), "test 95% CI": ci(boot(te, lambda i: M.roc_auc_score(up[i], p[i])))} for k, p in old.items()}

# interpretability: SHAP from XGBoost, permutation importance for logistic
def shap(model, X, cols):
    c = np.abs(model.get_booster().predict(xgb.DMatrix(X, feature_names=model.get_booster().feature_names), pred_contribs=True,
        iteration_range=(0, model.best_iteration+1)))[:,:-1].mean(0)
    return {cols[i]: {"mean |SHAP|": float(c[i])} for i in np.argsort(c)[::-1][:8]}
s = te.sample(min(20000, len(te)), random_state=42)
tables["SHAP: risk flag (XGBoost)"] = shap(fitted["risky"][0]["XGBoost"], s[RISK], RISK)
tables["SHAP: volatility (XGBoost)"] = shap(xv, std_x(s), FEATURES)
pi = permutation_importance(fitted["risky"][0]["Logistic"], s[RISK], s.risky, scoring="roc_auc", n_repeats=3, random_state=42).importances_mean
tables["Permutation importance: risk flag (Logistic)"] = {RISK[i]: {"AUC drop": float(pi[i])} for i in np.argsort(pi)[::-1][:8]}

# failure analysis by year and volatility level (cut points from training data)
lo, hi = tr.vol20.quantile([1/3, 2/3])
def breakdown(data, part):
    vp = vol_models[rec](data, part); risk = tasks["risky"]["XGBoost"](part)
    level = np.where(part.vol20 < lo, "calm", np.where(part.vol20 < hi, "medium", "volatile"))
    out = {}
    for name, m in [(f"year {y}", (part.date.dt.year == y).values) for y in sorted(part.date.dt.year.unique())] + [(l, level == l) for l in ("calm","medium","volatile")]:
        if m.sum() > 100:
            out[name] = {"rows": int(m.sum()), f"{rec} vol MAE": M.mean_absolute_error(part.vol[m], vp[m]),
                         "risk AUC": M.roc_auc_score(part.risky[m], risk[m])}
    return out
tables["Errors by year and volatility (test)"] = breakdown(df, te)

# frozen models on recent data: nothing is refitted or reselected
try:
    names = sorted(df.Name.unique())
    y = yf.download([n.replace(".","-") for n in names], start="2025-01-01", auto_adjust=True, group_by="ticker", progress=False)
    rec_raw = pd.concat([y[t].dropna().reset_index().assign(Name=t) for t in y.columns.levels[0] if len(y[t].dropna()) > 100])
    rec_raw.columns = [c if c == "Name" else c.lower() for c in rec_raw.columns]
    new = frame(rec_raw); part = new[new.full & (new.date >= "2025-04-01")]
    row = {f"{k} vol R2": M.r2_score(part.vol, f(new, part)) for k, f in vol_models.items() if k in ("HAR","XGBoost","LSTM")}
    row["risk AUC"] = M.roc_auc_score(part.risky, tasks["risky"]["XGBoost"](part))
    row["beat-median AUC"] = M.roc_auc_score(part.beat, tasks["beat"]["XGBoost"](part))
    tables["Out-of-time check, April 2025 onwards"] = {k: {"value": float(v)} for k, v in row.items()}
    tables["Errors by year, recent data"] = breakdown(new, part)
    findings.append(f"Recent data: {rec_raw.Name.nunique()} of {len(names)} original tickers still downloadable (survivorship bias).")
except Exception as e:
    findings.append(f"Recent-data check did not run: {e}")

json.dump({"findings": findings, "tables": tables}, open(OUT/"study.json","w"), indent=2, default=float)
res = json.load(open(OUT/"results.json")); res["vol_winner"] = max(("XGBoost","LSTM"), key=lambda k: M.r2_score(va.vol, val_pred[k]))
json.dump(res, open(OUT/"results.json","w"))
print("\n".join(findings))
for t, rows in tables.items(): print("\n"+t); print(pd.DataFrame(rows).T.to_string())
