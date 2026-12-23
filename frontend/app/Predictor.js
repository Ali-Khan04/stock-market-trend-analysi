"use client";
import { useState } from "react";

export default function Predictor() {
  const [symbol, setSymbol] = useState("AAPL"),
    [data, setData] = useState(),
    [msg, setMsg] = useState("");
  async function run() {
    setMsg("Fetching prices…");
    setData();
    try {
      const r = await fetch(
        "http://localhost:8000/api/live/" + encodeURIComponent(symbol),
      );
      if (!r.ok) throw new Error();
      setData(await r.json());
      setMsg("");
    } catch {
      setMsg("No prediction. Check the symbol and the API terminal.");
    }
  }
  return (
    <section>
      <h2>Predict the next 5 trading days</h2>
      <input
        aria-label="Stock symbol"
        value={symbol}
        onChange={(e) => setSymbol(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && run()}
      />{" "}
      <button onClick={run}>Predict</button>
      <p>{msg}</p>
      {data && (
        <>
          <p>
            {data.ticker} closed at ${data.price.toFixed(2)} on {data.as_of}.
          </p>
          {Object.entries(data.predictions).map(([name, p]) => (
            <p key={name} className={name === "LSTM" ? "a" : "b"}>
              {name}: {p.direction}. Model score {(p.prob_up * 100).toFixed(1)}
              %, test AUC {p.test_auc.toFixed(3)} (0.5 is a coin flip).
            </p>
          ))}
        </>
      )}
      <small>
        Coursework demo. These models have shown no reliable edge, so do not
        trade on them.
      </small>
    </section>
  );
}
