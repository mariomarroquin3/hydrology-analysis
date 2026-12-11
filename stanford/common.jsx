export const MODELS = {
  persistence: { label: 'Persistence (tomorrow = today)', short: 'Persistence', color: '#d28e05' },
  ridge: { label: 'Linear regression', short: 'Linear', color: '#00a888' },
  gbm_local: { label: 'Gradient boosting, local data', short: 'Boosting (local)', color: '#e76624' },
  gbm_up: { label: 'Gradient boosting + upstream flow', short: 'Boosting + upstream', color: '#338ced' },
}

export const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

export const fmt = (v, d = 0) =>
  v == null ? '–' : v.toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: d })

export const pct = (v) => (v == null ? '–' : `${Math.round(v * 100)}%`)

/** Relative error reduction of model b over model a, as a fraction. */
export const gain = (a, b) => 1 - b / a

export function Segmented({ options, value, onChange, label }) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} className={o.value === value ? 'on' : ''} aria-pressed={o.value === value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function StationSelect({ stations, value, onChange }) {
  return (
    <label className="field">
      <span>Location (upstream → downstream)</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {stations.map((s) => (
          <option key={s.key} value={s.key}>
            km {Math.round(s.km)} · {s.name}
          </option>
        ))}
      </select>
    </label>
  )
}

export function Stat({ label, value, note }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {note && <div className="stat-note">{note}</div>}
    </div>
  )
}

export function Card({ title, sub, children }) {
  return (
    <section className="card">
      {title && <h2>{title}</h2>}
      {sub && <p className="sub">{sub}</p>}
      {children}
    </section>
  )
}
