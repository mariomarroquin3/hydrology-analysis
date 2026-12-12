import { Area, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, MONTHS, StationSelect, fmt } from './common.jsx'
import monthly from './monthly.json'

const RAMP = [
  [13, 27, 46],
  [31, 102, 184],
  [53, 196, 240],
  [245, 176, 46],
  [255, 90, 82],
]
const heat = (t) => {
  const x = Math.min(Math.max(t, 0), 1) * (RAMP.length - 1)
  const i = Math.min(Math.floor(x), RAMP.length - 2)
  return `rgb(${RAMP[i].map((v, k) => Math.round(v + (RAMP[i + 1][k] - v) * (x - i))).join(',')})`
}

/** Every month of 86 years as a coloured cell. Colour = rank of that month's mean flow among all months at the station. */
function HeatCalendar({ station }) {
  const grid = monthly.stations[station.key]
  const values = grid.flat().filter((v) => v != null).sort((a, b) => a - b)
  const rank = (v) => values.findIndex((x) => x >= v) / (values.length - 1)
  return (
    <div className="heat">
      <div className="heat-grid" style={{ gridTemplateColumns: `28px repeat(${monthly.years.length}, 1fr)` }}>
        {MONTHS.map((m, month) => (
          <>
            <span key={`l${m}`} className="heat-month">
              {m}
            </span>
            {monthly.years.map((year, i) => {
              const v = grid[i][month]
              return (
                <i
                  key={`${m}${year}`}
                  className="heat-cell"
                  style={{ background: v == null ? 'transparent' : heat(rank(v)) }}
                  title={v == null ? `${m} ${year}: no data` : `${m} ${year}: ${fmt(v)} m³/s`}
                />
              )
            })}
          </>
        ))}
        <span />
        {monthly.years.map((year) => (
          <span key={year} className="heat-year">
            {year % 10 === 0 ? year : ''}
          </span>
        ))}
      </div>
      <div className="heat-legend">
        <span>Low flow</span>
        <i style={{ background: `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map(heat).join(',')})` }} />
        <span>High flow</span>
      </div>
    </div>
  )
}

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
            <Area dataKey="band" name="Usual range (10th–90th percentile)" stroke="none" fill="#338ced" fillOpacity={0.18} />
            <Line dataKey="median" name="Median" stroke="#338ced" strokeWidth={2} />
          </ComposedChart>
        </ResponsiveContainer>
      </Card>
      <Card title={`86 years in one picture: ${s.name}`} sub="Each cell is one month. Wet seasons light up every year; the brightest years stand out, such as 1969 and 1998. Hover for the value.">
        <HeatCalendar station={s} />
      </Card>
      <Card title="Biggest flow of each year" sub="m³/s, 1940–2025">
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={annual} margin={{ top: 8, right: 8, bottom: 4, left: 8 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="year" />
            <YAxis width={52} />
            <Tooltip formatter={(v) => [`${fmt(v)} m³/s`, 'Annual maximum']} />
            <Bar dataKey="max" fill="#338ced" />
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
