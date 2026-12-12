import { useMemo } from 'react'
import { Area, AreaChart, CartesianGrid, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { fmt } from './common.jsx'
import { flowColor, riverProfile } from './terrain3d.js'

const hex = (rgb) => `#${rgb.map((v) => Math.round(v * 255).toString(16).padStart(2, '0')).join('')}`

/** Side view of the river: ground height against distance, lit up where the flow is close to flood level. */
export default function RiverProfile({ stations, river, q, selected }) {
  const { points, dams } = useMemo(() => riverProfile(river, stations), [river, stations])
  const ratio = (km) => {
    // flow / flood threshold, interpolated between the two stations around this point
    const next = stations.findIndex((s) => s.km >= km)
    if (next < 0) return q.at(-1) / stations.at(-1).p95
    if (next === 0) return q[0] / stations[0].p95
    const a = stations[next - 1]
    const b = stations[next]
    const t = (km - a.km) / (b.km - a.km)
    return (q[next - 1] / a.p95) * (1 - t) + (q[next] / b.p95) * t
  }
  const last = points.at(-1).km
  // the line is drawn in short pieces, each coloured by the flow there (no gradients, so no external references)
  const PIECES = 40
  const size = Math.ceil(points.length / PIECES)
  const pieces = Array.from({ length: Math.ceil(points.length / size) }, (_, c) => {
    const mid = points[Math.min(c * size + Math.floor(size / 2), points.length - 1)]
    return { key: `piece${c}`, color: hex(flowColor(ratio(mid.km))) }
  })
  const rows = points.map((p, i) => {
    const row = { ...p, [`piece${Math.floor(i / size)}`]: p.elev }
    if (i % size === 0 && i > 0) row[`piece${i / size - 1}`] = p.elev // overlap one point so the pieces join
    return row
  })
  const elevationOf = (km) => points.reduce((best, p) => (Math.abs(p.km - km) < Math.abs(best.km - km) ? p : best), points[0]).elev

  return (
    <div className="card profile">
      <div className="timeline-head">
        <h2>Profile of the river</h2>
        <span className="muted">Ground height from the source to the sea. The colour follows the flow.</span>
      </div>
      <ResponsiveContainer width="100%" height={210}>
        <AreaChart data={rows} margin={{ top: 22, right: 18, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} />
          <XAxis dataKey="km" type="number" domain={[0, last]} tickFormatter={(v) => `${Math.round(v)} km`} />
          <YAxis width={52} tickFormatter={(v) => `${v} m`} />
          <Tooltip formatter={(v) => [`${fmt(v)} m`, 'Ground height']} labelFormatter={(km) => `km ${fmt(km)}`} filterNull />
          {dams.map((d) => (
            <ReferenceLine key={d.name} x={d.km} stroke="#8ea5bd" strokeDasharray="3 3" label={{ value: d.name.replace(' dam', ''), position: 'top', fill: '#8ea5bd', fontSize: 10 }} />
          ))}
          {pieces.map((p) => (
            <Area key={p.key} dataKey={p.key} stroke={p.color} strokeWidth={3} fill={p.color} fillOpacity={0.28} dot={false} activeDot={false} isAnimationActive={false} legendType="none" />
          ))}
          {stations.map((s) => (
            <ReferenceDot
              key={s.key}
              x={s.km}
              y={elevationOf(s.km)}
              r={s.key === selected ? 7 : 4.5}
              fill={hex(flowColor(q[stations.indexOf(s)] / s.p95))}
              stroke="#ffffff"
              strokeWidth={s.key === selected ? 2 : 1}
            />
          ))}
        </AreaChart>
      </ResponsiveContainer>
      <p className="muted">Heights come from the same elevation data as the 3D map. Dashed lines mark the dams along the river.</p>
    </div>
  )
}
