export const pct = (v) => `${(v * 100).toFixed(1)}%`;

export function Stat({ label, value }) {
  return (
    <div className="card stat">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

export function Bars({ rows, max, format }) {
  const top = max ?? Math.max(...rows.map((r) => r.value));
  return rows.map((r) => (
    <div className="bar" key={r.label}>
      <span>{r.label}</span>
      <div><i style={{ width: `${(r.value / top) * 100}%` }} /></div>
      <em>{format(r.value)}</em>
    </div>
  ));
}
