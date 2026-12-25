import { useState } from "react";
import { pct } from "./ui.jsx";

const YN = ["Yes", "No"];
const SELECTS = {
  gender: ["Female", "Male"],
  SeniorCitizen: ["No", "Yes"],
  Partner: YN,
  Dependents: YN,
  Contract: ["Month-to-month", "One year", "Two year"],
  PaymentMethod: ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
  PaperlessBilling: YN,
  PhoneService: YN,
  MultipleLines: YN,
  InternetService: ["Fiber optic", "DSL", "No"],
  OnlineSecurity: YN,
  OnlineBackup: YN,
  DeviceProtection: YN,
  TechSupport: YN,
  StreamingTV: YN,
  StreamingMovies: YN,
};
const INTERNET = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
const START = {
  gender: "Female", SeniorCitizen: "No", Partner: "No", Dependents: "No",
  Contract: "Month-to-month", PaymentMethod: "Electronic check", PaperlessBilling: "Yes",
  PhoneService: "Yes", MultipleLines: "No", InternetService: "Fiber optic",
  OnlineSecurity: "No", OnlineBackup: "No", DeviceProtection: "No", TechSupport: "No",
  StreamingTV: "No", StreamingMovies: "No", tenure: "5", MonthlyCharges: "80", TotalCharges: "",
};
const label = (k) => k.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/^./, (c) => c.toUpperCase());

export default function Predict() {
  const [form, setForm] = useState(START);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const set = (key, value) => {
    setForm({ ...form, [key]: value });
    setResult(null);
  };
  const disabled = (k) =>
    (INTERNET.includes(k) && form.InternetService === "No") ||
    (k === "MultipleLines" && form.PhoneService === "No");

  async function submit(e) {
    e.preventDefault();
    setBusy(true);
    setError("");
    const body = {
      ...form,
      SeniorCitizen: form.SeniorCitizen === "Yes" ? 1 : 0,
      tenure: Number(form.tenure),
      MonthlyCharges: Number(form.MonthlyCharges),
      TotalCharges: form.TotalCharges === "" ? null : Number(form.TotalCharges),
    };
    try {
      const r = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!r.ok) throw new Error(`Request failed (${r.status}). Check the values entered.`);
      setResult(await r.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const max = result && Math.max(...result.explanation.map((x) => Math.abs(x.impact)));

  return (
    <div className="predict">
      <form className="card" onSubmit={submit}>
        <h2>Customer details</h2>
        <div className="fields">
          {[["tenure", "Tenure (months)", 100, 1], ["MonthlyCharges", "Monthly charges ($)", 1000, 0.01],
            ["TotalCharges", "Total charges ($, optional)", undefined, 0.01]].map(([k, text, hi, step]) => (
            <label key={k}>
              {text}
              <input type="number" min="0" max={hi} step={step} required={k !== "TotalCharges"}
                     value={form[k]} onChange={(e) => set(k, e.target.value)} />
            </label>
          ))}
          {Object.entries(SELECTS).map(([k, options]) => (
            <label key={k}>
              {label(k)}
              <select value={form[k]} disabled={disabled(k)} onChange={(e) => set(k, e.target.value)}>
                {options.map((o) => <option key={o}>{o}</option>)}
              </select>
            </label>
          ))}
        </div>
        <button className="primary" disabled={busy}>{busy ? "Predicting…" : "Predict churn"}</button>
        {error && <p className="error">{error}</p>}
      </form>

      <section className="card">
        <h2>Result</h2>
        {!result && <p>Fill in the form and select Predict churn.</p>}
        {result && (
          <>
            <p className={`score ${result.risk}`}>{pct(result.probability)}</p>
            <p><b>{result.risk} risk</b>: {result.will_churn ? "likely to churn" : "likely to stay"}</p>
            <h3>Why? (SHAP)</h3>
            <p className="hint">Red raises the churn risk, green lowers it.</p>
            {result.explanation.map((x) => (
              <div className={`bar ${x.impact > 0 ? "up" : "down"}`} key={x.feature}>
                <span>{label(x.feature)}</span>
                <div><i style={{ width: `${(Math.abs(x.impact) / max) * 100}%` }} /></div>
                <em>{x.impact > 0 ? "+" : ""}{x.impact.toFixed(2)}</em>
              </div>
            ))}
          </>
        )}
      </section>
    </div>
  );
}
