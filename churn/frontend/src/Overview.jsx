import { Bars, Stat, pct } from "./ui.jsx";

const TITLES = {
  Contract: "Contract",
  InternetService: "Internet service",
  PaymentMethod: "Payment method",
  TenureGroup: "Tenure (months)",
  TechSupport: "Tech support",
};

export default function Overview({ eda }) {
  return (
    <>
      <div className="grid stats">
        <Stat label="Customers" value={eda.customers.toLocaleString()} />
        <Stat label="Churn rate" value={pct(eda.churn_rate)} />
        <Stat label="Average tenure" value={`${eda.avg_tenure.toFixed(1)} months`} />
        <Stat label="Average monthly bill" value={`$${eda.avg_monthly.toFixed(2)}`} />
      </div>
      <div className="grid">
        {Object.entries(eda.groups).map(([key, rows]) => (
          <section className="card" key={key}>
            <h2>Churn rate by {TITLES[key].toLowerCase()}</h2>
            <Bars max={1} format={pct} rows={rows.map((r) => ({ label: r.label, value: r.rate }))} />
          </section>
        ))}
      </div>
    </>
  );
}
