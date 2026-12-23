"use client";
import { useEffect, useState } from "react";
import Outlook from "./Outlook";
const API = "http://localhost:8000/api";
const RANGES = { "1M": 21, "3M": 63, "6M": 126, "1Y": 252, "2Y": 600 };
const get = async (u) => {
  const r = await fetch(API + u);
  if (!r.ok) throw 0;
  return r.json();
};

function Plot({ rows, lines, h = 260, hover, setHover, bars }) {
  const vals = rows
    .flatMap((r) => lines.map((l) => r[l[0]]))
    .concat(bars ? rows.map((r) => r.volume) : [])
    .filter((v) => v != null);
  const lo = bars ? 0 : Math.min(...vals),
    hi = Math.max(...vals),
    n = rows.length;
  const x = (i) => (i / (n - 1 || 1)) * 900,
    y = (v) => h - 5 - ((v - lo) / (hi - lo || 1)) * (h - 10);
  return (
    <svg
      viewBox={`0 0 900 ${h}`}
      width="100%"
      onMouseLeave={() => setHover()}
      onMouseMove={(e) => {
        const b = e.currentTarget.getBoundingClientRect();
        setHover(Math.round(((e.clientX - b.left) / b.width) * (n - 1)));
      }}
    >
      {bars &&
        rows.map((r, i) => (
          <rect
            key={i}
            x={x(i)}
            y={y(r.volume)}
            width={Math.max(700 / n, 1)}
            height={h - y(r.volume)}
            fill="#3b5080"
          />
        ))}
      {lines.map(([k, color]) => (
        <polyline
          key={k}
          fill="none"
          stroke={color}
          strokeWidth="2"
          points={rows
            .map((r, i) => (r[k] == null ? "" : `${x(i)},${y(r[k])}`))
            .join(" ")}
        />
      ))}
      {hover != null && (
        <line x1={x(hover)} x2={x(hover)} y1="0" y2={h} stroke="#93a4bd" />
      )}
    </svg>
  );
}

export default function Page() {
  const [q, setQ] = useState(""),
    [hits, setHits] = useState([]),
    [stock, setStock] = useState({ symbol: "AAPL", name: "Apple Inc." });
  const [data, setData] = useState(),
    [ai, setAi] = useState(),
    [range, setRange] = useState("6M"),
    [hover, setHover] = useState(),
    [err, setErr] = useState("");
  useEffect(() => {
    if (q.length < 2) return setHits([]);
    let stale = false;
    const t = setTimeout(
      () =>
        get("/search?q=" + encodeURIComponent(q))
          .then((h) => !stale && setHits(h))
          .catch(() => {}),
      300,
    );
    return () => {
      stale = true;
      clearTimeout(t);
    };
  }, [q]);
  useEffect(() => {
    let stale = false;
    setData();
    setAi();
    setErr("");
    setHover();
    get("/history/" + stock.symbol)
      .then((d) => !stale && setData(d))
      .catch(
        () =>
          !stale &&
          setErr("Could not load prices. Check the API and your internet."),
      );
    get("/live/" + stock.symbol)
      .then((d) => !stale && setAi(d))
      .catch(() => !stale && setAi(null));
    return () => {
      stale = true;
    };
  }, [stock]);
  const pick = (s) => {
    setStock(s);
    setQ("");
    setHits([]);
  };

  const rows = data?.slice(-RANGES[range]),
    at = rows && (rows[hover] || rows[rows.length - 1]);
  const year = data?.slice(-252).map((r) => r.close);
  const change = data && (data.at(-1).close / data.at(-2).close - 1) * 100;
  const period = rows && (rows.at(-1).close / rows[0].close - 1) * 100;
  const num = (v) => (v == null ? "n/a" : v.toFixed(2));
  return (
    <main>
      <input
        aria-label="Search stocks"
        placeholder="Search a company or symbol, e.g. Tesla"
        value={q}
        style={{ width: "100%", cursor: "text" }}
        onChange={(e) => setQ(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && hits[0] && pick(hits[0])}
      />
      {hits.map((h) => (
        <button
          key={h.symbol}
          onClick={() => pick(h)}
          style={{ display: "block", width: "100%", textAlign: "left" }}
        >
          {h.symbol}: {h.name}
        </button>
      ))}
      <h1>
        {stock.name} ({stock.symbol})
      </h1>
      <p>{err}</p>
      {!data && !err && <p>Loading prices…</p>}
      {rows && (
        <>
          <h2 style={{ fontSize: "2rem" }}>
            {num(data.at(-1).close)}{" "}
            <span style={{ color: change >= 0 ? "#5fd0b5" : "#e58fb1" }}>
              {change >= 0 ? "+" : ""}
              {num(change)}%
            </span>
          </h2>
          <nav style={{ display: "flex", gap: 8 }}>
            {Object.keys(RANGES).map((k) => (
              <button
                key={k}
                aria-pressed={k === range}
                onClick={() => {
                  setRange(k);
                  setHover();
                }}
              >
                {k}
              </button>
            ))}
          </nav>
          <div className="columns">
            <section>
              <small>
                {at.date}: close {num(at.close)},{" "}
                <span className="a">20-day average {num(at.sma20)}</span>,{" "}
                <span className="b">50-day average {num(at.sma50)}</span>
              </small>
              <Plot
                rows={rows}
                lines={[
                  ["close", "#e6edf7"],
                  ["sma20", "#7aa2ff"],
                  ["sma50", "#f2b84b"],
                ]}
                hover={hover}
                setHover={setHover}
              />
              <small>Volume {at.volume.toLocaleString()}</small>
              <Plot
                rows={rows}
                lines={[]}
                bars
                h={70}
                hover={hover}
                setHover={setHover}
              />
              <small>
                RSI (14 days) {num(at.rsi)}. Above 70 is often read as
                overbought, below 30 as oversold.
              </small>
              <Plot
                rows={rows}
                lines={[["rsi", "#5fd0b5"]]}
                h={90}
                hover={hover}
                setHover={setHover}
              />
            </section>
            <div>
              <section>
                <h2>Key numbers</h2>
                <p>
                  Change over {range}: {num(period)}%. 52-week range:{" "}
                  {num(Math.min(...year))} to {num(Math.max(...year))} (closing
                  prices).
                </p>
              </section>
              <section>
                <h2>Model outlook, next 5 trading days</h2>
                {ai === undefined && <p>Running models…</p>}
                {ai === null && <p>No model forecast for this symbol.</p>}
                {ai && (
                  <>
                    <Outlook ai={ai} closes={data.map((r) => r.close)} />
                    <p>
                      Expected daily volatility (LSTM):{" "}
                      {num(ai.volatility.LSTM)}%. Past 20 days:{" "}
                      {num(ai.recent_volatility)}%.{" "}
                      {ai.volatility.LSTM > ai.recent_volatility
                        ? "The model expects bigger swings."
                        : "The model expects smaller swings."}
                    </p>
                    <h2>Direction (experimental)</h2>
                    {Object.entries(ai.direction).map(([name, d]) => (
                      <p key={name}>
                        {name}: {d.call}
                      </p>
                    ))}
                    <p>
                      <small>
                        Demo output. In testing these calls were no better than
                        chance.
                      </small>
                    </p>
                  </>
                )}
                <p>
                  <small>Coursework only, not financial advice.</small>
                </p>
              </section>
            </div>
          </div>
        </>
      )}
    </main>
  );
}
