import { Area, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, fmt } from './common.jsx'
import live from './live.json'

const short = (d) => new Date(d).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' })

/** The most recent days and GEOGloWS' own forecast, refreshed by scripts/29_daily_update.py. */
export default function LatestDays({ station }) {
  const { recent, outlook } = live.stations[station.key]
  const byDate = new Map(recent.map((r) => [r.date, { date: r.date, final: r.final, recent: r.recent }]))
  for (const o of outlook) byDate.set(o.date, { ...byDate.get(o.date), date: o.date, outlook: o.med, range: [o.lo, o.hi] })
  const rows = [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date))
  const newest = [...recent].reverse().find((r) => r.recent != null)

  return (
    <Card
      title={`Latest days: ${station.name}`}
      sub={`Data updated ${short(live.updated)}, ${live.updated.slice(0, 4)}. Newest value: ${fmt(newest.recent, 1)} m³/s on ${short(newest.date)}. Final data reaches ${short(live.finalEnd)}.`}
    >
      <ResponsiveContainer width="100%" height={300}>
        <ComposedChart data={rows} margin={{ top: 8, right: 16, bottom: 4, left: 8 }}>
          <CartesianGrid vertical={false} />
          <XAxis dataKey="date" tickFormatter={short} minTickGap={28} />
          <YAxis width={52} />
          <Tooltip labelFormatter={short} formatter={(v) => (Array.isArray(v) ? `${fmt(v[0], 1)} – ${fmt(v[1], 1)} m³/s` : `${fmt(v, 1)} m³/s`)} />
          <Legend />
          <ReferenceLine x={live.updated} stroke="#8ea5bd" strokeDasharray="3 3" />
          <Area dataKey="range" name="Outlook range (middle 50%)" stroke="none" fill="#e76624" fillOpacity={0.2} isAnimationActive={false} />
          <Line dataKey="final" name="Final simulation" stroke="#338ced" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="recent" name="Preliminary (recent days)" stroke="#00a888" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="outlook" name="GEOGloWS 15-day forecast" stroke="#e76624" strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
      <p className="muted">
        Preliminary values and the 15-day forecast come from GEOGloWS, not from this project’s model, and can differ from the final simulation.
      </p>
    </Card>
  )
}
