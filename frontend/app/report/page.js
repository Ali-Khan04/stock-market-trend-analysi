"use client";
import { useEffect, useState } from "react";
const API = "http://localhost:8000/api";
const C = ["#7aa2ff", "#f2b84b", "#5fd0b5", "#e58fb1", "#93a4bd"];
const TABS = [
  "Overview",
  "Data",
  "Models",
  "Volatility",
  "Backtest",
  "Predict",
];
const f = (v) =>
  typeof v === "number"
    ? Number.isInteger(v)
      ? v.toLocaleString()
      : v.toFixed(3)
    : v;

function Chart({ title, series }) {
  const all = Object.values(series).flat(),
    lo = Math.min(...all),
    hi = Math.max(...all);
  return (
    <section>
      <h2>{title}</h2>
      <svg viewBox="0 0 600 220" width="100%">
        {Object.values(series).map((s, i) => (
          <polyline
            key={i}
            fill="none"
            stroke={C[i]}
            strokeWidth="2"
            points={s
              .map(
                (v, j) =>
                  `${(j / (s.length - 1 || 1)) * 600},${210 - ((v - lo) / (hi - lo || 1)) * 200}`,
              )
              .join(" ")}
          />
        ))}
      </svg>
      <small>
        Range {f(lo)} to {f(hi)}{" "}
      </small>
      {Object.keys(series).map((k, i) => (
        <span key={k} style={{ color: C[i], marginRight: 12 }}>
          {k}
        </span>
      ))}
    </section>
  );
}
function Table({ title, rows }) {
  const cols = Object.keys(Object.values(rows)[0]).filter(
    (c) => !["confusion", "threshold"].includes(c),
  );
  return (
    <section>
      <h2>{title}</h2>
      <table>
        <thead>
          <tr>
            <th></th>
            {cols.map((c) => (
              <th key={c}>{c.replaceAll("_", " ")}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {Object.entries(rows).map(([k, r]) => (
            <tr key={k}>
              <td>{k}</td>
              {cols.map((c) => (
                <td key={c}>{f(r[c])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

export default function Page() {
  const [st, setSt] = useState(),
    [r, setR] = useState(),
    [tab, setTab] = useState("Overview"),
    [err, setErr] = useState("");
  const [symbol, setSymbol] = useState("AAPL"),
    [d, setD] = useState();
  useEffect(() => {
    fetch(API + "/results")
      .then((x) => x.json())
      .then(setR)
      .catch(() => setErr("Cannot reach the API on port 8000."));
  }, []);
  useEffect(() => {
    fetch(API + "/study")
      .then((x) => (x.ok ? x.json() : null))
      .then(setSt)
      .catch(() => {});
  }, []);
  useEffect(() => {
    const go = () =>
      setTab(decodeURIComponent(location.hash.slice(1)) || "Overview");
    go();
    addEventListener("hashchange", go);
    return () => removeEventListener("hashchange", go);
  }, []);
  async function predict() {
    setD();
    setErr("");
    try {
      const x = await fetch(`${API}/live/${encodeURIComponent(symbol)}`);
      if (!x.ok) throw 0;
      setD(await x.json());
    } catch {
      setErr("No prediction. Check the symbol and the API terminal.");
    }
  }
  if (!r) return <main>{err || "Loading…"}</main>;
  const hist = (k, key) => r.history[k].map((h) => h[key]);
  return (
    <main>
      <h1>Stock-market trend analysis</h1>
      <p>
        Direction and volatility of S&amp;P 500 stocks over the next 5 trading
        days.
      </p>

      {tab === "Overview" && (
        <>
          <section>
            <h2>Findings</h2>
            <p>
              Best direction model by validation AUC: <b>{r.winner}</b> (test
              AUC {f(r.models[r.winner].test_auc)}, where 0.5 is chance).
            </p>
            <p>
              Best volatility model: <b>{r.vol_winner}</b> (test R²{" "}
              {f(r.volatility[r.vol_winner].r2)}, naive baseline{" "}
              {f(r.volatility["Naive (past 20 days)"].r2)}).
            </p>
          </section>
          <Table title="Dataset split (rows)" rows={{ Samples: r.split }} />
        </>
      )}

      {tab === "Study" &&
        (st ? (
          <>
            <section>
              <h2>Which decisions can price and volume history support?</h2>
              {st.findings.map((t) => (
                <p key={t}>{t}</p>
              ))}
            </section>
            {Object.entries(st.tables).map(([t, rows]) => (
              <Table key={t} title={t} rows={rows} />
            ))}
          </>
        ) : (
          <p>Run backend/study.py first.</p>
        ))}

      {tab === "Data" && (
        <>
          <Table
            title="Data quality"
            rows={{ "S&P 500, 2013-2018": r.quality }}
          />
          <Table
            title="Share of 5-day periods that rose"
            rows={{ Share: r.up_share }}
          />
          <section>
            <h2>Dataset columns</h2>
            <p>date, open, high, low, close, volume, Name</p>
          </section>
          <section>
            <h2>Classes (created from future closing prices)</h2>
            <p>Direction: Up, Not up</p>
            <p>Risk flag: Risky, Not risky</p>
            <p>Beats median stock: Yes, No</p>
            <p>Volatility has no classes because it is a number (regression).</p>
          </section>
        </>
      )}

      {tab === "Models" && (
        <>
          <Table title="Direction: test comparison" rows={r.models} />
          <Chart
            title="ROC curves (test)"
            series={{ ...r.roc, Chance: r.roc.LSTM.map((_, i) => i / 59) }}
          />
          {["LSTM", "GRU"].map((k) => (
            <Chart
              key={k}
              title={`${k} loss over 50 epochs`}
              series={{
                Training: hist(k, "train_loss"),
                Validation: hist(k, "val_loss"),
              }}
            />
          ))}
          {Object.entries(r.models).map(([k, m]) => (
            <Table
              key={k}
              title={`${k} confusion matrix`}
              rows={{
                "Actual down": {
                  "predicted down": m.confusion[0][0],
                  "predicted up": m.confusion[0][1],
                },
                "Actual up": {
                  "predicted down": m.confusion[1][0],
                  "predicted up": m.confusion[1][1],
                },
              }}
            />
          ))}
        </>
      )}

      {tab === "Volatility" && (
        <>
          <Table
            title="Volatility forecast on test data (log scale)"
            rows={r.volatility}
          />
          <Chart
            title="Volatility LSTM loss"
            series={{
              Training: hist("Volatility LSTM", "train_loss"),
              Validation: hist("Volatility LSTM", "val_loss"),
            }}
          />
        </>
      )}

      {tab === "Backtest" && (
        <>
          <Chart
            title="Growth of 1 unit on the test period"
            series={r.backtest}
          />
          <p>
            Buys the top 10% of stocks by model score every 5 days, with 0.1%
            cost per period. The market average pays no cost. The test period is
            short, so this is not proof of profit.
          </p>
        </>
      )}

      {tab === "Predict" && (
        <section>
          <h2>Live prediction</h2>
          <input
            aria-label="Stock symbol"
            value={symbol}
            onChange={(e) => setSymbol(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && predict()}
          />{" "}
          <button onClick={predict}>Predict</button>
          <p>{err}</p>
          {d && (
            <>
              <Chart
                title={`${d.ticker}, last 90 closes to ${d.as_of}`}
                series={{ Close: d.close }}
              />
              {Object.entries(d.direction).map(([k, p]) => (
                <p key={k}>
                  {k}: {p.call} (score {(p.score * 100).toFixed(1)}%, test AUC{" "}
                  {f(r.models[k].test_auc)})
                </p>
              ))}
              {Object.entries(d.volatility).map(([k, v]) => (
                <p key={k}>
                  {k} expected daily volatility: {v.toFixed(2)}% (past 20 days:{" "}
                  {d.recent_volatility.toFixed(2)}%)
                </p>
              ))}
            </>
          )}
        </section>
      )}
    </main>
  );
}
