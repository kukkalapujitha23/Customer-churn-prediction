import { useEffect, useState } from "react";
import Overview from "./Overview.jsx";
import Models from "./Models.jsx";
import Predict from "./Predict.jsx";

const TABS = ["Overview", "Models", "Predict"];

export default function App() {
  const [tab, setTab] = useState("Overview");
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    const get = (url) =>
      fetch(url).then((r) => {
        if (!r.ok) throw new Error(`${url} returned ${r.status}`);
        return r.json();
      });
    Promise.all([get("/api/eda"), get("/api/metrics")])
      .then(([eda, metrics]) => setData({ eda, metrics }))
      .catch((e) => setError(e.message));
  }, []);

  return (
    <main>
      <header>
        <h1>Customer Churn Dashboard</h1>
        <nav>
          {TABS.map((t) => (
            <button key={t} className={t === tab ? "active" : ""} onClick={() => setTab(t)}>
              {t}
            </button>
          ))}
        </nav>
      </header>
      {error && <p className="error">Cannot reach the API: {error}</p>}
      {!data && !error && <p>Loading…</p>}
      {data && tab === "Overview" && <Overview eda={data.eda} />}
      {data && tab === "Models" && <Models metrics={data.metrics} />}
      <div hidden={tab !== "Predict"}>
        <Predict />
      </div>
    </main>
  );
}
