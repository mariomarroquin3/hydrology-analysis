import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, Segmented, fmt, pct } from './common.jsx'

// Numbers below come from the original study of the Lower Lempa (REPORTE.md, sections 9.7 and 9.10).

const average = (values, months) => months.reduce((sum, m) => sum + values[m], 0) / months.length
const WET = [4, 5, 6, 7, 8, 9] // May–October
const DRY = [10, 11, 0, 1, 2, 3] // November–April

const ENSO = [
  { phase: 'El Niño', variance: 0.024 },
  { phase: 'Neutral', variance: 0.018 },
  { phase: 'La Niña', variance: 0.013 },
]

const COSTS = {
  1: { missed: 546, false: 234, recall: 0.66, precision: 0.82 },
  5: { missed: 204, false: 1130, recall: 0.87, precision: 0.55 },
  20: { missed: 74, false: 2488, recall: 0.95, precision: 0.38 },
  50: { missed: 38, false: 3560, recall: 0.98, precision: 0.3 },
}

const RACE = [
  { h: '1 day', arima: 0.182, linear: 0.147, boosting: 0.138, network: 0.147 },
  { h: '3 days', arima: 0.413, linear: 0.295, boosting: 0.259, network: 0.257 },
  { h: '7 days', arima: 0.566, linear: 0.525, boosting: 0.518, network: 0.512 },
]

const ARIMAX = [
  { h: '1 day', without: 0.182, withRain: 0.154, perfect: 0.154 },
  { h: '3 days', without: 0.413, withRain: 0.349, perfect: 0.301 },
  { h: '7 days', without: 0.566, withRain: 0.787, perfect: 0.392 },
]

function Question({ n, question, answer, children, caveat }) {
  return (
    <section className="card question" id={`q${n}`}>
      <div className="q-number">Question {n}</div>
      <h2>{question}</h2>
      <p className="answer">{answer}</p>
      {children}
      {caveat && <p className="muted">Careful: {caveat}</p>}
    </section>
  )
}

function Bars({ data, x, series, height = 240 }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 8, bottom: 4, left: 0 }} barGap={2}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey={x} interval={0} />
        <YAxis width={52} />
        <Tooltip />
        {series.length > 1 && <Legend />}
        {series.map(([key, name, color]) => (
          <Bar key={key} dataKey={key} name={name} fill={color} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  )
}

export default function Questions({ stations, results, setStation, go }) {
  const [cost, setCost] = useState(5)
  const c = COSTS[cost]
  const seasons = stations.map((s) => ({
    ...s,
    wet: Math.round(average(s.climatology.median, WET)),
    dry: Math.round(average(s.climatology.median, DRY)),
  }))

  return (
    <>
      <Card title="Research questions we answered" sub="Five questions about the river and the models, each with its short answer and the evidence behind it.">
        <ol className="findings">
          <li>Did the dry season become more variable, and does El Niño matter?</li>
          <li>What is worse: missing a flood or raising a false alarm?</li>
          <li>Do neural networks beat classical models?</li>
          <li>How much does Hurricane Mitch distort the model?</li>
          <li>Can a classical ARIMA model use rainfall?</li>
        </ol>
      </Card>

      <Question
        n={1}
        question="Did the dry season become more variable in the last 20 years, and is it linked to El Niño / La Niña?"
        answer="No significant change in the dry season. But its variability is linked to El Niño: it is higher in El Niño years and lower in La Niña years."
        caveat="The link is a correlation, not proof of cause, and it cannot be detected using only the last 20 seasons."
      >
        <p>
          Comparing 2007–2026 with 1987–2006, the variance ratio is 1.11 (90% interval 0.85 to 1.47), which includes “no change”. Over 76 seasons the
          correlation with the El Niño index is 0.48. An unplanned finding: variability did increase in the <strong>rainy</strong> season (p = 0.002).
        </p>
        <h3>Dry-season variability by El Niño phase (median variance of daily changes)</h3>
        <Bars data={ENSO} x="phase" series={[['variance', 'Variance', '#338ced']]} height={200} />
      </Question>

      <Question
        n={2}
        question="What is more critical: missing a flood (false negative) or a false alarm (false positive)?"
        answer="It depends on how much more a missed flood costs. If it costs at least 5 times a false alarm, warning more often is clearly worth it."
        caveat="The model cannot decide the cost ratio. That is a decision for the people who issue warnings."
      >
        <div className="field">
          <span>A missed flood costs … times a false alarm</span>
          <Segmented label="Cost ratio" value={cost} onChange={setCost} options={[1, 5, 20, 50].map((v) => ({ value: v, label: `${v}×` }))} />
        </div>
        <div className="stats">
          <div className="stat">
            <div className="stat-label">Flood days missed</div>
            <div className="stat-value">{fmt(c.missed)}</div>
          </div>
          <div className="stat">
            <div className="stat-label">False alarms</div>
            <div className="stat-value">{fmt(c.false)}</div>
          </div>
          <div className="stat">
            <div className="stat-label">Floods caught</div>
            <div className="stat-value">{pct(c.recall)}</div>
          </div>
          <div className="stat">
            <div className="stat-label">Alarms that were right</div>
            <div className="stat-value">{pct(c.precision)}</div>
          </div>
        </div>
        <p className="muted">3 days ahead, 86 years. The best rule is to warn when the flood probability is at least 1 / (1 + cost ratio).</p>
      </Question>

      <Question
        n={3}
        question="Do neural networks (GRU, LSTM) have a significant advantage over classical models that use rain?"
        answer="Over linear and additive models, yes. Over gradient boosting, no."
        caveat="All models underestimate the highest peaks."
      >
        <h3>Error by model (RMSE of log flow, lower is better)</h3>
        <Bars
          data={RACE}
          x="h"
          series={[
            ['arima', 'ARIMA, no rain', '#d28e05'],
            ['linear', 'Linear with rain', '#00a888'],
            ['boosting', 'Gradient boosting', '#e76624'],
            ['network', 'Neural network (GRU)', '#338ced'],
          ]}
        />
      </Question>

      <Question
        n={4}
        question="How does Hurricane Mitch (1998) affect the model’s parameters and scores?"
        answer="Very little. Removing it changes less than normal sampling noise does."
        caveat="Mitch does help a little in learning large floods."
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Measure</th>
                <th>With Mitch</th>
                <th>Without Mitch</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Flood threshold P95 (m³/s)</td>
                <td>907</td>
                <td>901</td>
              </tr>
              <tr>
                <td>Extreme threshold P99 (m³/s)</td>
                <td>1,632</td>
                <td>1,600</td>
              </tr>
              <tr>
                <td>50-year flood (m³/s)</td>
                <td>5,708</td>
                <td>5,580</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p>The 50-year flood moves by 128 m³/s, while its sampling uncertainty (bootstrap) is about ±716 m³/s.</p>
      </Question>

      <Question
        n={5}
        question="Can ARIMA use rainfall?"
        answer="Yes (ARIMAX). It improves the 1 and 3 day forecasts, but gets worse at 7 days and never catches up with gradient boosting."
        caveat="The “perfect rain forecast” line uses future rain, so it is an upper limit, not something available in practice."
      >
        <h3>Error (RMSE of log flow, lower is better)</h3>
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={ARIMAX} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="h" padding={{ left: 20, right: 20 }} />
            <YAxis width={52} />
            <Tooltip />
            <Legend />
            <Line dataKey="without" name="ARIMA, no rain" stroke="#d28e05" strokeWidth={2} isAnimationActive={false} />
            <Line dataKey="withRain" name="ARIMA with past rain" stroke="#338ced" strokeWidth={2} isAnimationActive={false} />
            <Line dataKey="perfect" name="With a perfect rain forecast" stroke="#00a888" strokeWidth={2} strokeDasharray="6 4" isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Question>

      <section className="card question" id="hypothesis">
        <div className="q-number">Hypothesis · not tested</div>
        <h2>Could dam operation explain the dry-season swings?</h2>
        <p className="answer">
          Idea: in the dry season the dams hold water for irrigation, so the Lower Lempa keeps falling, and later they open the gates and the flow jumps up.
          Repeated cycles would raise the variance and make the distribution very different from a normal one.
        </p>
        <p>What the model data show:</p>
        <ul>
          <li>
            Dry-season daily changes have very heavy tails at all 7 stations (excess kurtosis 10.6 to 14.7, against 1.0 to 2.0 in the rainy season). A normal
            distribution would have 0.
          </li>
          <li>The flow falls on 61–71% of dry-season days, with falling streaks of up to 63 days.</li>
          <li>
            But 81–94% of the sudden rises fall on days with rain (more than 5 mm in 3 days), when only 13% of ordinary days have it. The tails are not heavier
            downstream of the dams.
          </li>
        </ul>
        <p className="muted">
          Careful: the GEOGloWS model does not simulate dams or gates, so these data cannot confirm or reject the idea. Testing it needs measured flow
          downstream of the dams or the operating records of the reservoirs. Some jumps (36–55% in December–March) do not match rain, but that does not show
          they are releases.
        </p>
      </section>

      <Card title="The seasons: rainy vs. dry" sub="Typical flow at each station, May–October compared with November–April (m³/s)">
        <Bars
          data={seasons}
          x="name"
          series={[
            ['wet', 'Rainy season', '#338ced'],
            ['dry', 'Dry season', '#d28e05'],
          ]}
          height={280}
        />
        <p>
          The dry season is calm but holds the biggest surprises: sudden jumps are far more extreme from November to April (excess kurtosis 10.8) than
          from May to October (1.9). A model that assumes a bell curve underestimates them.
        </p>
      </Card>

      <Card title={`The ${stations.length} stations`} sub="Virtual stations: points of the GEOGloWS model along the river, not physical gauges. Select one to see its forecasts.">
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Station</th>
                <th>km</th>
                <th>Elevation (m)</th>
                <th>Rainy season (m³/s)</th>
                <th>Dry season (m³/s)</th>
                <th>Flood threshold (m³/s)</th>
                <th>3-day error</th>
              </tr>
            </thead>
            <tbody>
              {seasons.map((s) => (
                <tr key={s.key}>
                  <td>
                    <button
                      className="link"
                      onClick={() => {
                        setStation(s.key)
                        go('forecast')
                      }}
                    >
                      {s.name}
                    </button>
                    <div className="muted">{s.desc}</div>
                  </td>
                  <td>{fmt(s.km)}</td>
                  <td>{fmt(s.elevation)}</td>
                  <td>{fmt(s.wet)}</td>
                  <td>{fmt(s.dry)}</td>
                  <td>{fmt(s.p95)}</td>
                  <td>{fmt(results[s.key].metrics.gbm_up[3].rmse_log, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  )
}
