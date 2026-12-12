import { createElement, useState } from 'react'
import katex from 'katex'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, Segmented, Stat, StationSelect, fmt, pct } from './common.jsx'
import prob from './prob.json'

// KaTeX writes the formula as MathML (no extra stylesheet or fonts). The markup is turned into React
// elements instead of being injected as raw HTML.
const toReact = (node, key) => {
  if (node.nodeType === 3) return node.textContent
  if (node.nodeType !== 1) return null
  const props = { key }
  for (const { name, value } of node.attributes) {
    if (name === 'xmlns') continue
    if (name === 'class') props.className = value
    else if (name === 'style') {
      props.style = Object.fromEntries(
        value
          .split(';')
          .filter(Boolean)
          .map((rule) => {
            const [prop, val] = rule.split(':')
            return [prop.trim().replace(/-(\w)/g, (_, c) => c.toUpperCase()), val.trim()]
          }),
      )
    } else props[name] = value
  }
  return createElement(node.localName, props, ...[...node.childNodes].map((child, i) => toReact(child, i)))
}

const Formula = ({ tex }) => {
  const html = katex.renderToString(tex, { output: 'mathml', displayMode: true })
  const body = new DOMParser().parseFromString(html, 'text/html').body
  return <div className="formula">{[...body.childNodes].map((node, i) => toReact(node, i))}</div>
}

/** Gumbel distribution fitted to the annual maxima by the method of moments. */
function gumbel(values) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length
  const sd = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / (values.length - 1))
  const beta = (sd * Math.sqrt(6)) / Math.PI
  return { mu: mean - 0.5772 * beta, beta }
}

const percent = (p) => (p < 0.01 ? '<1%' : pct(p))

export default function Probability({ stations, results, station, setStation }) {
  const [h, setH] = useState(3)
  const [years, setYears] = useState(10)
  const [level, setLevel] = useState(0.5)
  const s = stations.find((x) => x.key === station)
  const c = prob[station][h]

  const pFlood = c.flood / c.n
  const pHigh = c.high / c.n
  const pHighGivenFlood = c.both / c.flood
  const pFloodGivenHigh = c.both / c.high
  const pFloodGivenLow = (c.flood - c.both) / (c.n - c.high)

  const { mu, beta } = gumbel(s.annual.max)
  const threshold = Math.round(s.p95 + level * (s.max - s.p95))
  const pYear = 1 - Math.exp(-Math.exp(-(threshold - mu) / beta))
  const curve = Array.from({ length: 50 }, (_, i) => ({ n: i + 1, p: 1 - (1 - pYear) ** (i + 1) }))

  return (
    <>
      <div className="filters">
        <StationSelect stations={stations} value={station} onChange={setStation} />
        <div className="field">
          <span>Days ahead</span>
          <Segmented label="Days ahead" value={h} onChange={setH} options={[1, 3, 7].map((v) => ({ value: v, label: String(v) }))} />
        </div>
      </div>

      <Card
        title="1. If the river is high today, how likely is a flood soon?"
        sub={`“High today” means above the 75th percentile (${fmt(prob[station].p75)} m³/s). “Flood” means above the 95th percentile (${fmt(s.p95)} m³/s), ${h} day${h > 1 ? 's' : ''} later. Counted over ${fmt(c.n)} days.`}
      >
        <div className="stats">
          <Stat label="Any day: P(flood)" value={percent(pFlood)} />
          <Stat label="High today: P(flood | high)" value={percent(pFloodGivenHigh)} />
          <Stat label="Not high today: P(flood | not high)" value={percent(pFloodGivenLow)} />
        </div>
        <p>Bayes’ theorem gets the same answer from the other direction:</p>
        <Formula tex={String.raw`P(\text{flood}\mid\text{high})=\frac{P(\text{high}\mid\text{flood})\,P(\text{flood})}{P(\text{high})}`} />
        <Formula tex={String.raw`=\frac{${pHighGivenFlood.toFixed(3)}\times ${pFlood.toFixed(3)}}{${pHigh.toFixed(3)}}=${pFloodGivenHigh.toFixed(3)}`} />
      </Card>

      <Card title="2. How likely is a very large flood in your lifetime?" sub="The biggest flow of each year is modelled with a Gumbel distribution, a standard choice for extremes.">
        <Formula tex={String.raw`P(\text{annual max}>x)=1-\exp\!\left(-e^{-(x-\mu)/\beta}\right),\quad \mu=${Math.round(mu)},\ \beta=${Math.round(beta)}`} />
        <label className="field">
          <span>Flood size: {fmt(threshold)} m³/s</span>
          <input type="range" min="0" max="1" step="0.02" value={level} onChange={(e) => setLevel(+e.target.value)} />
        </label>
        <label className="field">
          <span>Time span: {years} years</span>
          <input type="range" min="1" max="50" value={years} onChange={(e) => setYears(+e.target.value)} />
        </label>
        <div className="stats">
          <Stat label="In any one year" value={percent(pYear)} />
          <Stat label={`At least once in ${years} years`} value={percent(1 - (1 - pYear) ** years)} />
        </div>
        <Formula tex={String.raw`P(\text{at least one in }n\text{ years})=1-(1-p)^{n}`} />
        <ResponsiveContainer width="100%" height={220}>
          <AreaChart data={curve} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="n" tickFormatter={(v) => `${v} y`} />
            <YAxis width={44} domain={[0, 1]} tickFormatter={pct} />
            <Tooltip formatter={(v) => [percent(v), 'At least one flood']} labelFormatter={(v) => `${v} years`} />
            <Area dataKey="p" stroke="#338ced" strokeWidth={2} fill="#338ced" fillOpacity={0.18} isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
        <p className="muted">This assumes each year is independent and the climate stays as it was in 1940–2025.</p>
      </Card>

      <Card title="3. How sure is each forecast?" sub="Every forecast comes with a 90% range, built with a method called split conformal prediction.">
        <p>
          The model’s errors on years it did not train on (2011–2015) are collected, separately for the rainy and dry seasons. Their 5th and 95th
          percentiles are added to each new forecast:
        </p>
        <Formula tex={String.raw`\log q_{t+h}\in\left[\hat y_{t+h}+Q_{0.05}(e),\ \hat y_{t+h}+Q_{0.95}(e)\right]`} />
        <p>
          On the 2016–2026 test years, the range at {s.name} contained the true value <strong>{pct(results[station].coverage[h])}</strong> of the
          time, {h} day{h > 1 ? 's' : ''} ahead. The target was 90%.
        </p>
      </Card>
    </>
  )
}
