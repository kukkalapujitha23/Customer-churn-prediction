import { Bars, Stat, pct } from "./ui.jsx";

export default function Models({ metrics }) {
  const { test, comparison, best_model, threshold, importance } = metrics;
  const [[tn, fp], [fn, tp]] = test.confusion;
  return (
    <>
      <h2>Best model: {best_model} (decision threshold {threshold.toFixed(2)})</h2>
      <div className="grid stats">
        <Stat label="ROC-AUC" value={test.auc.toFixed(3)} />
        <Stat label="Recall" value={pct(test.recall)} />
        <Stat label="Precision" value={pct(test.precision)} />
        <Stat label="F1 score" value={test.f1.toFixed(3)} />
        <Stat label="Accuracy" value={pct(test.accuracy)} />
      </div>
      <div className="grid">
        <section className="card wide">
          <h2>Model comparison (cross-validated ROC-AUC)</h2>
          <table>
            <thead><tr><th>Model</th><th>Default</th><th>Tuned</th><th>PR-AUC (default)</th></tr></thead>
            <tbody>
              {comparison.map((m) => (
                <tr key={m.model} className={m.model === best_model ? "best" : ""}>
                  <td>{m.model}</td>
                  <td>{m.cv_auc.toFixed(4)}</td>
                  <td>{m.tuned_auc.toFixed(4)}</td>
                  <td>{m.cv_pr_auc.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
        <section className="card">
          <h2>Confusion matrix (test set)</h2>
          <table>
            <thead><tr><th></th><th>Predicted stay</th><th>Predicted churn</th></tr></thead>
            <tbody>
              <tr><th>Stayed</th><td>{tn}</td><td>{fp}</td></tr>
              <tr><th>Churned</th><td>{fn}</td><td>{tp}</td></tr>
            </tbody>
          </table>
        </section>
        <section className="card">
          <h2>Most influential features (mean |SHAP|)</h2>
          <Bars format={(v) => v.toFixed(2)}
                rows={importance.map((i) => ({ label: i.feature, value: i.value }))} />
        </section>
      </div>
    </>
  );
}
