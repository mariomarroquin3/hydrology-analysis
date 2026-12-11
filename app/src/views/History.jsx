import { Area, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, MONTHS, StationSelect, fmt } from '../common.jsx'

export default function History({ stations, study, station, setStation }) {
  const s = stations.find((x) => x.key === station)
  const clim = MONTHS.map((month, i) => ({
    month,
    median: s.climatology.median[i],
    band: [s.climatology.p10[i], s.climatology.p90[i]],
  }))
  const annual = s.annual.year.map((year, i) => ({ year, max: s.annual.max[i], mean: s.annual.mean[i] }))

  return (
    <>
      <div className="filters">
        <StationSelect stations={stations} value={station} onChange={setStation} />
      </div>
      <Card title={`A year on the river: ${s.name}`} sub="Daily flow by month, 1940–2026 (m³/s). Two rainy peaks with a mid-summer dry spell.">
        <ResponsiveContainer width="100%" height={300}>
          <ComposedChart data={clim} margin={{ top: 8, right: 8, bottom: 4, left: 8 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="month" />
            <YAxis width={52} />
            <Tooltip formatter={(v) => (Array.isArray(v) ? `${fmt(v[0])} – ${fmt(v[1])} m³/s` : `${fmt(v)} m³/s`)} />
            <Legend />
            <Area dataKey="band" name="Usual range (10th–90th percentile)" stroke="none" fill="#257de0" fillOpacity={0.18} />
            <Line dataKey="median" name="Median" stroke="#257de0" strokeWidth={2} />
          </ComposedChart>
        </ResponsiveContainer>
      </Card>
      <Card title="Biggest flow of each year" sub="m³/s, 1940–2025">
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={annual} margin={{ top: 8, right: 8, bottom: 4, left: 8 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="year" />
            <YAxis width={52} />
            <Tooltip formatter={(v) => [`${fmt(v)} m³/s`, 'Annual maximum']} />
            <Bar dataKey="max" fill="#257de0" />
          </BarChart>
        </ResponsiveContainer>
      </Card>
      <Card title="How rare is a big flood? (Lower Lempa)" sub="Peak flow expected once every N years (Gumbel fit to annual maxima)">
        <table>
          <thead>
            <tr>
              <th>Once every</th>
              <th>Peak flow (m³/s)</th>
            </tr>
          </thead>
          <tbody>
            {study.returnLevels.map((x) => (
              <tr key={x.T_anios}>
                <td>{x.T_anios} years</td>
                <td>{fmt(x.gumbel_m3s)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </>
  )
}
