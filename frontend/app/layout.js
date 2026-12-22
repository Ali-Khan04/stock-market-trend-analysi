import "./globals.css";
export const metadata = { title: "Stock-Market Trend Analysis" };
const REPORT = ["Overview", "Study", "Data", "Models", "Volatility", "Backtest", "Predict"];
export default function Layout({ children }) {
  return (<html lang="en"><body>
    <header><strong>Stock-Market Trend Analysis</strong><small>S&amp;P 500 volatility and risk study</small></header>
    <div className="shell">
      <aside>
        <a href="/">Stock analyser</a>
        <h3>Model report</h3>
        {REPORT.map((t) => <a key={t} href={"/report#" + t}>{t}</a>)}
      </aside>
      <div>{children}</div>
    </div>
  </body></html>);
}
