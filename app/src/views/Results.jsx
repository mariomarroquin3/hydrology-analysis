import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, MODELS, MONTHS, Segmented, StationSelect, fmt, gain, pct } from '../common.jsx'

const HORIZONS = [1, 2, 3, 4, 5, 6, 7]

export default function Results({ stations, results, study, station, setStation }) {
  const [h, setH] = useState(3)
  const r = results[station]
  const s = stations.find((x) => x.key === station)

  const byStation = stations.map((st) => ({
    name: st.name,
    ...Object.fromEntries(Object.keys(MODELS).map((m) => [m, results[st.key].metrics[m][h].rmse_log])),
  }))
  const byHorizon = HORIZONS.map((k) => ({ h: k, ...Object.fromEntries(Object.keys(MODELS).map((m) => [m, r.metrics[m][k].nse])) }))
  const byMonth = MONTHS.map((month, i) => ({ month, error: r.monthError[h][i] }))

  const upGain = (k) => gain(results.bajolempa.metrics.gbm_local[k].rmse_log, results.bajolempa.metrics.gbm_up[k].rmse_log)
  const upstreamGain = stations.map((st) => ({
    name: st.name,
    n: results[st.key].nUpstream,
    value: gain(results[st.key].metrics.gbm_local[h].rmse_log, results[st.key].metrics.gbm_up[h].rmse_log),
  }))
  const low = results.bajolempa
  const top = stations[0]
  const coverages = stations.map((st) => results[st.key].coverage[h])
  const flood = low.flood[h].gbm_up

  return (
    <>
      <div className="filters">
        <div className="field">
          <span>How far ahead</span>
          <Segmented label="Forecast horizon" value={h} onChange={setH} options={[1, 3, 7].map((v) => ({ value: v, label: `${v} day${v > 1 ? 's' : ''}` }))} />
        </div>
        <StationSelect stations={stations} value={station} onChange={setStation} />
      </div>

      <Card title={`What we learned (${h}-day forecasts, test years 2016–2026)`}>
        <ol className="findings">
          <li>
            <strong>Upstream data helps most far downstream and at short range.</strong> At the Lower Lempa, adding the flow of upstream locations
            cuts the error by {pct(upGain(1))} at 1 day, {pct(upGain(3))} at 3 days and only {pct(upGain(7))} at 7 days.
          </li>
          <li>
            <strong>Big downstream reaches are easier to predict than headwaters.</strong> Error of the extended model is{' '}
            {fmt(low.metrics.gbm_up[h].rmse_log, 2)} at the Lower Lempa against {fmt(results[top.key].metrics.gbm_up[h].rmse_log, 2)} at {top.name}.
          </li>
          <li>
            <strong>The extended model has the lowest error at the Lower Lempa.</strong> It is{' '}
            {pct(gain(low.metrics.ridge[h].rmse_log, low.metrics.gbm_up[h].rmse_log))} better than linear regression and{' '}
            {pct(gain(low.metrics.persistence[h].rmse_log, low.metrics.gbm_up[h].rmse_log))} better than assuming nothing changes.
          </li>
          <li>
            <strong>Floods are the hard part.</strong> {h} day{h > 1 ? 's' : ''} ahead at the Lower Lempa, the extended model catches{' '}
            {pct(flood.recall)} of flood days and {pct(flood.precision)} of its alarms are correct. Linear regression catches{' '}
            {pct(low.flood[h].ridge.recall)} and persistence {pct(low.flood[h].persistence.recall)}, so a lower average error does not guarantee
            better flood detection.
          </li>
          <li>
            <strong>Check the uncertainty range.</strong> A 90% range should contain 90% of days; here it contains between{' '}
            {pct(Math.min(...coverages))} and {pct(Math.max(...coverages))}, depending on the location.
          </li>
        </ol>
      </Card>

      <Card title="Error by location and model" sub="RMSE of log flow. Lower is better.">
        <ResponsiveContainer width="100%" height={340}>
          <BarChart data={byStation} margin={{ top: 8, right: 8, bottom: 4, left: 8 }} barGap={2}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="name" interval={0} tick={{ fontSize: 11 }} height={44} />
            <YAxis width={40} />
            <Tooltip formatter={(v) => fmt(v, 3)} />
            <Legend />
            {Object.entries(MODELS).map(([key, m]) => (
              <Bar key={key} dataKey={key} name={m.short} fill={m.color} radius={[4, 4, 0, 0]} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </Card>

      <div className="two">
        <Card title="How much upstream data helps" sub="Error reduction vs. the same model without it">
          <table>
            <thead>
              <tr>
                <th>Location</th>
                <th>Points upstream</th>
                <th>Error reduction</th>
              </tr>
            </thead>
            <tbody>
              {upstreamGain.map((g) => (
                <tr key={g.name}>
                  <td>{g.name}</td>
                  <td>{g.n}</td>
                  <td>{g.n === 0 ? '– (nothing upstream)' : `${fmt(g.value * 100, 1)}%`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card title={`Flood detection at ${s.name}`} sub={`Days above ${fmt(s.p95)} m³/s, ${h} day${h > 1 ? 's' : ''} ahead`}>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Caught</th>
                <th>Missed</th>
                <th>False alarms</th>
                <th>Recall</th>
                <th>Precision</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(MODELS).map(([key, m]) => {
                const f = r.flood[h][key]
                return (
                  <tr key={key}>
                    <td>{m.short}</td>
                    <td>{f.tp}</td>
                    <td>{f.fn}</td>
                    <td>{f.fp}</td>
                    <td>{pct(f.recall)}</td>
                    <td>{pct(f.precision)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </Card>
      </div>

      <div className="two">
        <Card title={`Skill fades with distance in time: ${s.name}`} sub="Nash–Sutcliffe efficiency (1 = perfect, 0 = no better than the average)">
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={byHorizon} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="h" tickFormatter={(v) => `${v} d`} />
              <YAxis width={40} tickFormatter={(v) => v.toFixed(1)} />
              <Tooltip formatter={(v) => fmt(v, 2)} labelFormatter={(v) => `${v} days ahead`} />
              <Legend />
              {Object.entries(MODELS).map(([key, m]) => (
                <Line key={key} dataKey={key} name={m.short} stroke={m.color} strokeWidth={2} dot={{ r: 3 }} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </Card>
        <Card title={`When is it wrong? ${s.name}`} sub={`Error of the extended model by month, ${h} day${h > 1 ? 's' : ''} ahead`}>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={byMonth} margin={{ top: 8, right: 8, bottom: 4, left: 0 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="month" interval={0} tick={{ fontSize: 11 }} />
              <YAxis width={40} />
              <Tooltip formatter={(v) => [fmt(v, 3), 'RMSE of log flow']} />
              <Bar dataKey="error" fill="#257de0" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <Card
        title="Earlier study: nine models at the Lower Lempa"
        sub="RMSE of log flow with 86-year cross-validation. This used a different evaluation than the charts above, so compare only within this table."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>1 day</th>
                <th>3 days</th>
                <th>7 days</th>
              </tr>
            </thead>
            <tbody>
              {[...new Set(study.modelComparison.map((x) => x.modelo))].map((name) => (
                <tr key={name}>
                  <td>{STUDY_NAMES[name] ?? name}</td>
                  {[1, 3, 7].map((k) => (
                    <td key={k}>{fmt(study.modelComparison.find((x) => x.modelo === name && x.h === k)?.rmse_log, 3)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  )
}

const STUDY_NAMES = {
  arima: 'ARIMA (flow only)',
  arx_lin: 'Linear ARX (with rain)',
  gam: 'GAM',
  lgbm_noacc: 'LightGBM, no accumulated rain',
  lgbm: 'LightGBM',
  gru_p: 'GRU (rain)',
  lstm_p: 'LSTM (rain)',
  gru_qp: 'GRU (flow + rain)',
  lstm_qp: 'LSTM (flow + rain)',
}
