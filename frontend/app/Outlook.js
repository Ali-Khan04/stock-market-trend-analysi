export default function Outlook({ ai, closes }) {
  const price = closes.at(-1),
    past = closes.slice(-30),
    vol = ai.volatility.LSTM / 100;
  const band = [0, 1, 2, 3, 4, 5].map((d) => [
    price * Math.exp(-vol * Math.sqrt(d)),
    price * Math.exp(vol * Math.sqrt(d)),
  ]);
  const all = past.concat(band.flat()),
    lo = Math.min(...all),
    hi = Math.max(...all);
  const x = (i) => (i / 34) * 330 + 5,
    y = (v) => 165 - ((v - lo) / (hi - lo || 1)) * 155;
  const low = band[5][0],
    high = band[5][1];
  const bars = [
    ["Past 20 days", ai.recent_volatility],
    ["LSTM forecast", ai.volatility.LSTM],
    ["XGBoost forecast", ai.volatility.XGBoost],
  ];
  const max = Math.max(...bars.map((b) => b[1]));
  return (
    <>
      <svg
        viewBox="0 0 340 175"
        width="100%"
        role="img"
        aria-label="Recent closes and expected 5-day range"
      >
        <polygon
          fill="#7aa2ff44"
          points={band
            .map((b, d) => `${x(29 + d)},${y(b[1])}`)
            .concat(band.map((b, d) => `${x(29 + d)},${y(b[0])}`).reverse())
            .join(" ")}
        />
        <polyline
          fill="none"
          stroke="#e6edf7"
          strokeWidth="2"
          points={past.map((v, i) => `${x(i)},${y(v)}`).join(" ")}
        />
        <line
          x1={x(29)}
          x2={x(29)}
          y1="0"
          y2="175"
          stroke="#93a4bd"
          strokeDasharray="4"
        />
      </svg>
      <p>
        Rough 5-day range: {low.toFixed(2)} to {high.toFixed(2)}. The shaded
        area shows size of movement, not direction.
      </p>
      <h2>Expected daily volatility</h2>
      {bars.map(([name, v]) => (
        <div key={name}>
          <small>
            {name}: {v.toFixed(2)}%
          </small>
          <div
            className="bar"
            style={{
              width: `${(v / max) * 100}%`,
              background: name === "Past 20 days" ? "#93a4bd" : "#7aa2ff",
            }}
          />
        </div>
      ))}
      <small>
        The range is one standard deviation derived from the LSTM forecast. Its
        coverage has not been tested.
      </small>
    </>
  );
}
