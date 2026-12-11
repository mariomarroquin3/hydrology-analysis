import { useMemo, useState } from 'react'
import { Area, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, Segmented, StationSelect, fmt, pct } from './common.jsx'
import LatestDays from './LatestDays.jsx'
import citala from './series_citala.json'
import metapan from './series_metapan.json'
import santaana from './series_santaana.json'
import nuevaconcepcion from './series_nuevaconcepcion.json'
import cerrongrande from './series_cerrongrande.json'
import oriente from './series_oriente.json'
import bajolempa from './series_bajolempa.json'

const SERIES = { citala, metapan, santaana, nuevaconcepcion, cerrongrande, oriente, bajolempa }

const DAY = 86400000

export default function Forecast({ stations, results, station, setStation }) {
  const [h, setH] = useState(3)
  const [year, setYear] = useState(2024)
  const [log, setLog] = useState(false)
  const series = SERIES[station]
  const s = stations.find((x) => x.key === station)
  const r = results[station]

  const rows = useMemo(() => {
    const start = Date.parse(series.start)
    const out = []
    series.q.forEach((q, i) => {
      const date = new Date(start + i * DAY).toISOString().slice(0, 10)
      if (!date.startsWith(String(year))) return
      const lo = series[`lo${h}`][i]
      const hi = series[`hi${h}`][i]
      out.push({ date, observed: q, forecast: series[`p${h}`][i], band: lo == null ? null : [lo, hi] })
    })
    return out
  }, [series, h, year])

  const years = Array.from({ length: 11 }, (_, i) => 2016 + i)
  const m = r.metrics.gbm_up[h]

  return (
    <>
      <div className="filters">
        <StationSelect stations={stations} value={station} onChange={setStation} />
        <div className="field">
          <span>How far ahead</span>
          <Segmented label="Forecast horizon" value={h} onChange={setH} options={[1, 3, 7].map((v) => ({ value: v, label: `${v} day${v > 1 ? 's' : ''}` }))} />
        </div>
        <label className="field">
          <span>Test year</span>
          <select value={year} onChange={(e) => setYear(+e.target.value)}>
            {years.map((y) => (
              <option key={y}>{y}</option>
            ))}
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={log} onChange={(e) => setLog(e.target.checked)} /> Log scale
        </label>
      </div>

      <Card
        title={`${s.name}: forecast vs. simulated flow, ${year}`}
        sub={`Each point was forecast ${h} day${h > 1 ? 's' : ''} earlier, without knowing future rain. Test-period NSE ${fmt(m.nse, 2)}, typical error ${fmt(m.mape, 0)}%, the 90% band contains the value ${pct(r.coverage[h])} of the time.`}
      >
        <ResponsiveContainer width="100%" height={380}>
          <ComposedChart data={rows} margin={{ top: 8, right: 16, bottom: 4, left: 8 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="date" tickFormatter={(d) => new Date(d).toLocaleString('en-US', { month: 'short', timeZone: 'UTC' })} minTickGap={30} />
            <YAxis width={52} scale={log ? 'log' : 'linear'} domain={log ? ['auto', 'auto'] : [0, 'auto']} allowDataOverflow={log} />
            <Tooltip formatter={(v) => (Array.isArray(v) ? `${fmt(v[0])} – ${fmt(v[1])} m³/s` : `${fmt(v, 1)} m³/s`)} />
            <Legend />
            <ReferenceLine y={s.p95} stroke="#ff5a52" strokeDasharray="5 4" label={{ value: 'Flood threshold (P95)', position: 'insideTopLeft', fontSize: 12 }} />
            <Area dataKey="band" name="90% range" stroke="none" fill="#338ced" fillOpacity={0.18} isAnimationActive={false} />
            <Line dataKey="observed" name="Simulated flow (GEOGloWS)" stroke="#e8f1fa" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            <Line dataKey="forecast" name="Forecast" stroke="#338ced" strokeWidth={2} dot={false} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </Card>

      <LatestDays station={s} />

      <Card title="The 7 days after the data ends" sub={`Forecast from ${s.lastDate}, when the flow was ${fmt(s.lastQ)} m³/s. This is a snapshot, not a live feed.`}>
        <div className="week">
          {s.latest.map((d) => (
            <div key={d.date} className={d.q > s.p95 ? 'day alert' : 'day'}>
              <div className="muted">{new Date(d.date).toLocaleString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' })}</div>
              <strong>{fmt(d.q)}</strong>
              <div className="muted">
                {fmt(d.lo)}–{fmt(d.hi)}
              </div>
              {d.q > s.p95 && <div>⚠ flood level</div>}
            </div>
          ))}
        </div>
        <p className="muted">Flow in m³/s, with the 90% range below.</p>
      </Card>
    </>
  )
}
