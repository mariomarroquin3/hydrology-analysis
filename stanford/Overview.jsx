import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, Stat, fmt, gain, pct } from './common.jsx'
import HeroTerrain from './HeroTerrain.jsx'

export default function Overview({ stations, results, river, go, setStation }) {
  const low = results.bajolempa.metrics
  const vsPersistence = gain(low.persistence[3].rmse_log, low.gbm_up[3].rmse_log)
  const vsLocal = gain(low.gbm_local[3].rmse_log, low.gbm_up[3].rmse_log)
  const profile = stations.map((s) => ({ km: s.km, mean: s.mean, name: s.name }))

  return (
    <>
      <div className="hero">
        <HeroTerrain stations={stations} river={river} />
        <div className="hero-text">
        <div className="eyebrow">Machine learning · Probability · 3D simulation</div>
        <h1>How much water will the Lempa River carry in the next days?</h1>
        <p>
          The Lempa is El Salvador’s longest river. It supplies drinking water and hydropower, and its lower valley floods. This project
          forecasts its daily flow 1 to 7 days ahead at {stations.length} locations, using 86 years of simulated flow and rainfall.
        </p>
        <div className="actions">
          <button className="primary" onClick={() => go('simulator')}>▶ Launch the 3D simulator</button>
          <button onClick={() => go('results')}>See the results</button>
        </div>
        </div>
      </div>

      <div className="stats">
        <Stat label="Locations modelled" value={stations.length} note={`across ${fmt(stations.at(-1).km - stations[0].km)} km of river`} />
        <Stat label="Daily data" value="1940–2026" note="tested on 2016–2026, never used in training" />
        <Stat label="3-day error vs. naive forecast" value={`−${pct(vsPersistence)}`} note="Lower Lempa, RMSE of log flow" />
        <Stat label="Gain from upstream data" value={`−${pct(vsLocal)}`} note="3-day error, Lower Lempa" />
      </div>

      <div className="steps">
        {[
          ['01', 'Collect', '86 years of daily river flow at 7 points, plus rain at 11 points across the basin.'],
          ['02', 'Learn', 'Gradient boosting learns how rain and upstream water become flow downstream.'],
          ['03', 'Forecast', 'Every forecast comes with a 90% range, tested on years the model never saw.'],
          ['04', 'Simulate', 'Replay historic floods on a 3D model of the basin and watch the river respond.'],
        ].map(([n, title, text]) => (
          <div key={n} className="step">
            <span>{n}</span>
            <h2>{title}</h2>
            <p>{text}</p>
          </div>
        ))}
      </div>

      <Card title="The river grows as it flows to the Pacific" sub="Average simulated flow (m³/s) by distance along the main channel">
        <ResponsiveContainer width="100%" height={260}>
          <AreaChart data={profile} margin={{ top: 8, right: 16, bottom: 20, left: 8 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="km" type="number" domain={['dataMin', 'dataMax']} tickFormatter={(v) => `${Math.round(v)} km`} />
            <YAxis width={44} />
            <Tooltip formatter={(v) => [`${fmt(v, 1)} m³/s`, 'Mean flow']} labelFormatter={(km) => profile.find((p) => p.km === km)?.name} />
            <Area dataKey="mean" stroke="#338ced" strokeWidth={2} fill="#338ced" fillOpacity={0.15} dot={{ r: 4 }} />
          </AreaChart>
        </ResponsiveContainer>
      </Card>

      <Card title="Locations" sub="Select one to see its forecasts">
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Location</th>
                <th>km</th>
                <th>Mean flow (m³/s)</th>
                <th>Flood threshold, P95 (m³/s)</th>
                <th>Record (m³/s)</th>
              </tr>
            </thead>
            <tbody>
              {stations.map((s) => (
                <tr key={s.key}>
                  <td>
                    <button className="link" onClick={() => { setStation(s.key); go('forecast') }}>{s.name}</button>
                    <div className="muted">{s.desc}</div>
                  </td>
                  <td>{fmt(s.km)}</td>
                  <td>{fmt(s.mean, 1)}</td>
                  <td>{fmt(s.p95)}</td>
                  <td>
                    {fmt(s.max)} <span className="muted">({s.maxDate.slice(0, 4)})</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  )
}
