import { useEffect, useMemo, useRef, useState } from 'react'
import { Bar, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { Card, Segmented, Stat, fmt, pct } from './common.jsx'
import { Formula } from './Formula.jsx'
import learn from './learn.json'
import prob from './prob.json'
import {
  FEATURES,
  gumbelLogLik,
  gumbelMle,
  gumbelMoments,
  gumbelProfile,
  linPredict,
  makeNet,
  mean,
  netForward,
  netStep,
  normalCdf,
  normalPdf,
  ols,
  poissonPmf,
  r2,
  rmse,
  sd,
} from './learn.js'

const BLUE = '#338ced'
const ORANGE = '#e76624'
const GREEN = '#00a888'
const AMBER = '#d28e05'
const margin = { top: 8, right: 12, bottom: 4, left: 0 }
const flowTick = (v) => fmt(Math.exp(v))
const f2 = (v) => (Math.abs(v) < 1e-9 ? '0' : v.toFixed(2))

/** Histogram of ln(daily flow) as density, one point per bin. */
function histogram(L) {
  const { lo, width, counts } = L.hist
  return counts.map((c, i) => ({ x: lo + width * (i + 0.5), density: c / (L.n * width) }))
}

function Slider({ label, min, max, step, value, onChange }) {
  return (
    <label className="field">
      <span>
        {label}
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} />
    </label>
  )
}

// ------------------------------------------------------------------ random variables
export function RandomVariables({ s }) {
  const L = learn[s.key]
  const bins = useMemo(() => histogram(L), [L])
  const lo = L.hist.lo
  const hi = lo + L.hist.width * L.hist.counts.length
  const [x, setX] = useState(Math.log(s.p95))
  const data = bins.map((b) => ({ ...b, fit: normalPdf(b.x, L.lnMean, L.lnSd) }))

  // P(Q > e^x) from the histogram (linear inside the bin) and from the fitted lognormal
  const pos = (x - lo) / L.hist.width
  const whole = Math.min(Math.max(Math.floor(pos), 0), L.hist.counts.length - 1)
  const below = L.hist.counts.slice(0, whole).reduce((a, b) => a + b, 0) + L.hist.counts[whole] * Math.min(Math.max(pos - whole, 0), 1)
  const empirical = 1 - below / L.n
  const model = 1 - normalCdf(x, L.lnMean, L.lnSd)

  const c = prob[s.key][3]
  const pHigh = c.high / c.n
  const pFlood = c.flood / c.n
  const pBoth = c.both / c.n

  return (
    <>
      <Card title="Daily flow as a random variable" sub={`Every day the river carries some flow Q. Before we look, Q is uncertain, so we describe it with a distribution. Here: ${fmt(L.n)} days at ${s.name}.`}>
        <div className="stats">
          <Stat label="Mean E[Q]" value={`${fmt(L.qMean)} m³/s`} note="the average over all days" />
          <Stat label="Median" value={`${fmt(s.median)} m³/s`} note="half the days are below" />
          <Stat label="Std. deviation" value={`${fmt(L.qSd)} m³/s`} note="bigger than the mean: heavy right tail" />
        </div>
        <p>
          The mean sits far above the median because a few huge floods pull it up. Flow is positive and skewed, so it is easier to model its{' '}
          <strong>logarithm</strong>, which looks like a bell curve. If ln Q follows a normal distribution, Q is <em>lognormal</em>.
        </p>
        <Formula tex={String.raw`E[X]=\sum_x x\,P(X=x)\ \ \text{or}\ \ \int x\,f(x)\,dx,\qquad \operatorname{Var}(X)=E[X^2]-E[X]^2`} />
        <ResponsiveContainer width="100%" height={260}>
          <ComposedChart data={data} margin={margin}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="x" type="number" domain={[lo, hi]} tickFormatter={flowTick} tickCount={8} />
            <YAxis width={44} tickFormatter={(v) => v.toFixed(2)} />
            <Tooltip formatter={(v, name) => [v.toFixed(3), name]} labelFormatter={(v) => `about ${fmt(Math.exp(v))} m³/s`} />
            <Bar dataKey="density" name="Observed days" fill={BLUE} fillOpacity={0.55} isAnimationActive={false} />
            <Line dataKey="fit" name="Lognormal fit" stroke={ORANGE} strokeWidth={2.5} dot={false} isAnimationActive={false} />
            <ReferenceLine x={x} stroke="#ffffff" strokeDasharray="4 3" />
          </ComposedChart>
        </ResponsiveContainer>
        <p className="muted">Horizontal axis: flow in m³/s on a log scale. Bars: share of days. Orange: the normal curve fitted to ln Q.</p>
      </Card>

      <Card title="How often is the flow above a level?" sub="The probability P(Q > x) is the area of the distribution to the right of x. Move the white line.">
        <Slider label={`Level x: ${fmt(Math.exp(x))} m³/s`} min={lo + 0.3} max={hi - 0.1} step={0.02} value={x} onChange={setX} />
        <div className="stats">
          <Stat label="Counted in the data" value={pct(empirical) === '0%' ? '<1%' : pct(empirical)} note="share of days above x" />
          <Stat label="Lognormal model" value={pct(model) === '0%' ? '<1%' : pct(model)} note="1 − Φ((ln x − μ)/σ)" />
        </div>
        <Formula tex={String.raw`P(Q>x)=1-\Phi\!\left(\frac{\ln x-\mu}{\sigma}\right),\qquad \mu=${L.lnMean.toFixed(2)},\ \sigma=${L.lnSd.toFixed(2)}`} />
        <p className="muted">
          The bell curve is only a rough fit: dry and rainy days form two groups, so the real distribution is flatter, and the extreme tail is where it matters most. The next topic uses a distribution made for extremes.
        </p>
      </Card>

      <Card title="Are “high today” and “flood in 3 days” independent?" sub="Two events are independent when knowing one tells you nothing about the other. Then P(A and B) = P(A)·P(B).">
        <div className="stats">
          <Stat label="P(high today)" value={pct(pHigh)} />
          <Stat label="P(flood in 3 days)" value={pct(pFlood)} />
          <Stat label="If independent: P(A)·P(B)" value={pct(pHigh * pFlood)} />
          <Stat label="What the data says: P(A and B)" value={pct(pBoth)} />
        </div>
        <p>
          The data says the two happen together about <strong>{fmt(pBoth / (pHigh * pFlood), 1)} times</strong> more often than chance would give. That dependence is
          exactly why a forecast is possible: today’s flow carries information about the future.
        </p>
        <Formula tex={String.raw`\frac{P(A\cap B)}{P(A)P(B)}=\frac{${pBoth.toFixed(4)}}{${(pHigh * pFlood).toFixed(4)}}=${(pBoth / (pHigh * pFlood)).toFixed(1)}`} />
      </Card>
    </>
  )
}

// ------------------------------------------------------------------ maximum likelihood
export function Likelihood({ s }) {
  const L = learn[s.key]
  const bins = useMemo(() => histogram(L), [L])
  const lo = L.hist.lo
  const hi = lo + L.hist.width * L.hist.counts.length
  const [mu, setMu] = useState(L.lnMean - 1)
  const [sigma, setSigma] = useState(L.lnSd * 1.5)
  useEffect(() => {
    setMu(L.lnMean - 1)
    setSigma(L.lnSd * 1.5)
  }, [L])

  // log-likelihood of a normal model for ln Q, written with the sample mean and variance
  const ll = (m, sg) => -L.n * Math.log(sg) - (L.n / 2) * Math.log(2 * Math.PI) - (L.n * (L.lnSd ** 2 + (L.lnMean - m) ** 2)) / (2 * sg ** 2)
  const best = ll(L.lnMean, L.lnSd)
  const data = bins.map((b) => ({ ...b, fit: normalPdf(b.x, mu, sigma) }))

  // Gumbel on the yearly maxima
  const maxima = s.annual.max
  const mle = useMemo(() => gumbelMle(maxima), [maxima])
  const mom = useMemo(() => gumbelMoments(maxima), [maxima])
  const profile = useMemo(() => {
    const s0 = sd(maxima)
    return Array.from({ length: 60 }, (_, i) => {
      const beta = s0 * (0.35 + (i * 1.9) / 59)
      return { beta, ll: gumbelProfile(maxima, beta).ll }
    })
  }, [maxima])
  const ret = (g, T) => g.mu - g.beta * Math.log(-Math.log(1 - 1 / T))
  const llMom = gumbelLogLik(maxima, mom.mu, mom.beta)

  // Poisson on the number of flood events per year
  const events = L.floodEvents
  const lambda = mean(events)
  const variance = events.reduce((a, b) => a + (b - lambda) ** 2, 0) / events.length
  const days = L.floodDays
  const dayMean = mean(days)
  const dayVar = days.reduce((a, b) => a + (b - dayMean) ** 2, 0) / days.length
  const top = Math.max(...events)
  const counts = Array.from({ length: top + 1 }, (_, k) => ({
    k,
    observed: events.filter((e) => e === k).length / events.length,
    poisson: poissonPmf(k, lambda),
  }))

  return (
    <>
      <Card title="Maximum likelihood: the parameters that make the data most likely" sub="Pick a model, then choose its parameters so the data we really saw would have been as probable as possible.">
        <Formula tex={String.raw`\hat\theta=\arg\max_\theta\ \ell(\theta),\qquad \ell(\theta)=\sum_{i=1}^{n}\ln f(x_i\mid\theta)`} />
        <p>
          Try it on the daily flow. The curve is a normal distribution for ln Q. Move its centre and spread and watch the log-likelihood: it is highest at one single
          place.
        </p>
        <Slider label={`Centre μ: ${f2(mu)}`} min={L.lnMean - 2.5} max={L.lnMean + 2.5} step={0.02} value={mu} onChange={setMu} />
        <Slider label={`Spread σ: ${f2(sigma)}`} min={L.lnSd * 0.4} max={L.lnSd * 2.2} step={0.01} value={sigma} onChange={setSigma} />
        <div className="stats">
          <Stat label="Log-likelihood of your curve" value={fmt(ll(mu, sigma))} />
          <Stat label="Best possible (MLE)" value={fmt(best)} note={`μ̂ = ${f2(L.lnMean)}, σ̂ = ${f2(L.lnSd)}`} />
        </div>
        <button className="primary" onClick={() => (setMu(L.lnMean), setSigma(L.lnSd))}>
          Jump to the maximum likelihood fit
        </button>
        <ResponsiveContainer width="100%" height={240}>
          <ComposedChart data={data} margin={margin}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="x" type="number" domain={[lo, hi]} tickFormatter={flowTick} tickCount={8} />
            <YAxis width={44} tickFormatter={(v) => v.toFixed(2)} />
            <Bar dataKey="density" fill={BLUE} fillOpacity={0.55} isAnimationActive={false} />
            <Line dataKey="fit" stroke={ORANGE} strokeWidth={2.5} dot={false} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
        <p>For the normal distribution, setting the derivative of ℓ to zero gives the answer in closed form: the sample mean and variance.</p>
        <Formula tex={String.raw`\hat\mu=\frac1n\sum_i \ln q_i=${L.lnMean.toFixed(3)},\qquad \hat\sigma^2=\frac1n\sum_i(\ln q_i-\hat\mu)^2=${(L.lnSd ** 2).toFixed(3)}`} />
      </Card>

      <Card title="Extreme floods: a Gumbel fit by maximum likelihood" sub={`The biggest flow of each of ${maxima.length} years at ${s.name}. No closed form here, so we search for the best β.`}>
        <p>
          The curve shows the log-likelihood as β changes (for every β, the best μ is used). Its peak is the maximum likelihood estimate. The method of moments,
          used in the Bayes & extremes tab, is a quicker recipe that lands a little to the side.
        </p>
        <ResponsiveContainer width="100%" height={240}>
          <ComposedChart data={profile} margin={margin}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="beta" type="number" domain={['dataMin', 'dataMax']} tickFormatter={(v) => fmt(v)} />
            <YAxis width={56} domain={[(dataMin) => Math.round(Math.max(dataMin, mle.ll - 60)), Math.ceil(mle.ll + 4)]} allowDataOverflow tickFormatter={(v) => fmt(v)} />
            <Tooltip formatter={(v) => [fmt(v), 'Log-likelihood']} labelFormatter={(v) => `β = ${fmt(v)}`} />
            <Line dataKey="ll" stroke={BLUE} strokeWidth={2.5} dot={false} isAnimationActive={false} />
            <ReferenceLine x={mle.beta} stroke={GREEN} label={{ value: 'MLE', fill: GREEN, position: 'top', fontSize: 11 }} />
            <ReferenceLine x={mom.beta} stroke={AMBER} strokeDasharray="4 3" label={{ value: 'moments', fill: AMBER, position: 'insideTopRight', fontSize: 11 }} />
          </ComposedChart>
        </ResponsiveContainer>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Method</th>
                <th>μ</th>
                <th>β</th>
                <th>Log-likelihood</th>
                <th>Flood expected once in 100 years</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Maximum likelihood</td>
                <td>{fmt(mle.mu)}</td>
                <td>{fmt(mle.beta)}</td>
                <td>{fmt(mle.ll)}</td>
                <td>{fmt(ret(mle, 100))} m³/s</td>
              </tr>
              <tr>
                <td>Method of moments</td>
                <td>{fmt(mom.mu)}</td>
                <td>{fmt(mom.beta)}</td>
                <td>{fmt(llMom)}</td>
                <td>{fmt(ret(mom, 100))} m³/s</td>
              </tr>
            </tbody>
          </table>
        </div>
        <Formula tex={String.raw`\ell(\mu,\beta)=\sum_i\left[-\ln\beta-\frac{x_i-\mu}{\beta}-e^{-(x_i-\mu)/\beta}\right]`} />
        <p className="muted">By construction MLE has the higher log-likelihood. With only {maxima.length} yearly maxima the two answers for rare floods can differ a lot, which is a reminder of how uncertain extremes are.</p>
      </Card>

      <Card title="Counting floods: a Poisson fit" sub="A flood event is a run of days above the flood threshold (P95); a new event starts after 5 days below it. How many events per year?">
        <Formula tex={String.raw`P(N=k)=\frac{\lambda^{k}e^{-\lambda}}{k!},\qquad \hat\lambda_{\text{MLE}}=\frac1n\sum_i k_i=${lambda.toFixed(2)}`} />
        <ResponsiveContainer width="100%" height={220}>
          <ComposedChart data={counts} margin={margin}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="k" />
            <YAxis width={44} tickFormatter={pct} />
            <Tooltip formatter={(v, name) => [pct(v), name]} labelFormatter={(k) => `${k} events in a year`} />
            <Bar dataKey="observed" name="Observed years" fill={BLUE} fillOpacity={0.6} isAnimationActive={false} />
            <Line dataKey="poisson" name="Poisson (λ̂)" stroke={ORANGE} strokeWidth={2.5} dot={{ r: 3 }} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
        <div className="stats">
          <Stat label="Flood events per year" value={`mean ${lambda.toFixed(1)}`} note={`variance ${variance.toFixed(1)} · a Poisson has variance = mean`} />
          <Stat label="Flood days per year" value={`mean ${dayMean.toFixed(1)}`} note={`variance ${dayVar.toFixed(0)} · far larger than the mean`} />
        </div>
        <p>
          Events fit a Poisson well: they arrive about independently. Flood <em>days</em> do not, because one event lasts several days and wet years stack up many of
          them. When the variance is much bigger than the mean, the Poisson assumption fails.
        </p>
      </Card>
    </>
  )
}

// ------------------------------------------------------------------ data prepared for regression and the network
const SPLIT = 2011

function useDataset(s, featureKey) {
  return useMemo(() => {
    const L = learn[s.key]
    const feat = FEATURES.find((f) => f.key === featureKey)
    const train = L.rows.filter((r) => r[0] < SPLIT)
    const test = L.rows.filter((r) => r[0] >= SPLIT)
    return { feat, train, test, Xtr: train.map(feat.pick), ytr: train.map((r) => r[4]), Xte: test.map(feat.pick), yte: test.map((r) => r[4]) }
  }, [s.key, featureKey])
}

// ------------------------------------------------------------------ regression
export function Regression({ s }) {
  const [set, setSet] = useState('q')
  const d = useDataset(s, set)
  const w = useMemo(() => ols(d.Xtr, d.ytr), [d])
  const predTr = d.Xtr.map((x) => linPredict(w, x))
  const predTe = d.Xte.map((x) => linPredict(w, x))
  const errTr = rmse(predTr, d.ytr)
  const errTe = rmse(predTe, d.yte)

  const names = ['intercept', 'ln flow today', 'change since 3 days ago', 'sin(day of year)', 'cos(day of year)']
  const single = useMemo(() => {
    const dd = d.train.map((r) => [r[2], r[4]])
    const w1 = ols(dd.map((p) => [p[0]]), dd.map((p) => p[1]))
    const xs = dd.map((p) => p[0])
    return { dd, w1, lo: Math.min(...xs), hi: Math.max(...xs) }
  }, [d])
  const cloud = single.dd.map(([x, y]) => ({ x, y }))
  const check = d.yte.map((y, i) => ({ x: predTe[i], y }))
  const lo = Math.min(...d.yte, ...predTe)
  const hi = Math.max(...d.yte, ...predTe)

  return (
    <>
      <Card title="Regression: predicting the flow 7 days ahead" sub={`A sample of ${fmt(learn[s.key].rows.length)} days at ${s.name}. We learn from the years before ${SPLIT} (${d.train.length} days) and are graded on the years after (${d.test.length} days) that the model never saw.`}>
        <Formula tex={String.raw`\ln q_{t+7}=w_0+w_1\ln q_t+\dots+\varepsilon,\qquad \varepsilon\sim\mathcal N(0,\sigma^2)`} />
        <div className="field">
          <span>Inputs</span>
          <Segmented label="Inputs" value={set} onChange={setSet} options={FEATURES.map((f) => ({ value: f.key, label: f.label }))} />
        </div>
        <div className="grid-2">
          <div>
            <h3>Today vs 7 days later (training days)</h3>
            <ResponsiveContainer width="100%" height={260}>
              <ScatterChart margin={margin}>
                <CartesianGrid />
                <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} tickFormatter={flowTick} name="today" />
                <YAxis dataKey="y" type="number" domain={['dataMin', 'dataMax']} tickFormatter={flowTick} width={48} name="in 7 days" />
                <Scatter data={cloud} fill={BLUE} fillOpacity={0.45} isAnimationActive={false} />
                <ReferenceLine
                  segment={[
                    { x: single.lo, y: linPredict(single.w1, [single.lo]) },
                    { x: single.hi, y: linPredict(single.w1, [single.hi]) },
                  ]}
                  stroke={ORANGE}
                  strokeWidth={2.5}
                />
              </ScatterChart>
            </ResponsiveContainer>
            <p className="muted">Each dot is a day. Orange: the least-squares line using only today’s flow.</p>
          </div>
          <div>
            <h3>Predicted vs actual (unseen years)</h3>
            <ResponsiveContainer width="100%" height={260}>
              <ScatterChart margin={margin}>
                <CartesianGrid />
                <XAxis dataKey="x" type="number" domain={[lo, hi]} tickFormatter={flowTick} name="predicted" />
                <YAxis dataKey="y" type="number" domain={[lo, hi]} tickFormatter={flowTick} width={48} name="actual" />
                <Scatter data={check} fill={GREEN} fillOpacity={0.55} isAnimationActive={false} />
                <ReferenceLine segment={[{ x: lo, y: lo }, { x: hi, y: hi }]} stroke="#ffffff88" strokeDasharray="4 3" />
              </ScatterChart>
            </ResponsiveContainer>
            <p className="muted">On the dashed line the prediction is perfect.</p>
          </div>
        </div>
        <div className="stats">
          <Stat label="Error on unseen years" value={`×${Math.exp(errTe).toFixed(2)}`} note={`RMSE ${errTe.toFixed(3)} in ln units: typically off by this factor`} />
          <Stat label="R² on unseen years" value={r2(predTe, d.yte).toFixed(2)} note="share of the variation explained" />
          <Stat label="Error on training years" value={errTr.toFixed(3)} note="RMSE in ln units" />
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Weight</th>
                <th>Value</th>
              </tr>
            </thead>
            <tbody>
              {w.map((v, i) => (
                <tr key={names[i]}>
                  <td>{names[i]}</td>
                  <td>{v.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="Regression is maximum likelihood in disguise" sub="If the errors are Gaussian, the likelihood is large exactly when the squared errors are small.">
        <Formula tex={String.raw`\ell(w,\sigma)=-n\ln\sigma-\frac{n}{2}\ln 2\pi-\frac{1}{2\sigma^2}\sum_i\bigl(y_i-w^\top x_i\bigr)^2`} />
        <p>
          Maximising over <em>w</em> means minimising the sum of squared errors, which is least squares. The best <em>w</em> solves the normal equations, and the best
          σ is the training RMSE ({errTr.toFixed(3)}).
        </p>
        <Formula tex={String.raw`\hat w=(X^\top X)^{-1}X^\top y`} />
        <p className="muted">
          Flow today explains most of next week’s flow. Adding the time of year helps because the rainy season is predictable. The full model of this project adds rain
          and uses 86 years of daily data.
        </p>
      </Card>
    </>
  )
}

// ------------------------------------------------------------------ neural network
const EPOCHS = 3000

export function NeuralNet({ s }) {
  const d = useDataset(s, 'season')
  const [hidden, setHidden] = useState(8)
  const [running, setRunning] = useState(false)
  const [curve, setCurve] = useState([])
  const [epoch, setEpoch] = useState(0)
  const [view, setView] = useState({ pred: [] })
  const net = useRef(null)

  // standardise inputs and target with the training days only
  const prep = useMemo(() => {
    const mu = d.Xtr[0].map((_, i) => mean(d.Xtr.map((r) => r[i])))
    const sg = d.Xtr[0].map((_, i) => sd(d.Xtr.map((r) => r[i])))
    const ym = mean(d.ytr)
    const ys = sd(d.ytr)
    const z = (x) => x.map((v, i) => (v - mu[i]) / sg[i])
    return { Xtr: d.Xtr.map(z), ytr: d.ytr.map((v) => (v - ym) / ys), Xte: d.Xte.map(z), ys, ym }
  }, [d])
  const linear = useMemo(() => {
    const w = ols(d.Xtr, d.ytr)
    return rmse(d.Xte.map((x) => linPredict(w, x)), d.yte)
  }, [d])

  const evaluate = (n, e) => {
    const p = (X) => X.map((x) => netForward(n.params, x).out * prep.ys + prep.ym)
    const trainPred = p(prep.Xtr)
    const testPred = p(prep.Xte)
    return { epoch: e, train: rmse(trainPred, d.ytr), test: rmse(testPred, d.yte), testPred }
  }

  const reset = () => {
    net.current = makeNet(prep.Xtr[0].length, hidden)
    const first = evaluate(net.current, 0)
    setCurve([{ epoch: 0, train: first.train, test: first.test }])
    setEpoch(0)
    setView({ pred: first.testPred })
    setRunning(false)
  }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(reset, [prep, hidden])

  useEffect(() => {
    if (!running) return undefined
    const id = setInterval(() => {
      const n = net.current
      for (let i = 0; i < 25; i++) netStep(n, prep.Xtr, prep.ytr, 0.01)
      const e = n.t
      const r = evaluate(n, e)
      setEpoch(e)
      setCurve((c) => [...c, { epoch: e, train: r.train, test: r.test }])
      setView({ pred: r.testPred })
      if (e >= EPOCHS) setRunning(false)
    }, 45)
    return () => clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, prep])

  const last = curve[curve.length - 1] || { train: 0, test: 0 }
  const best = curve.reduce((a, b) => (b.test < a.test ? b : a), curve[0] || { test: Infinity, epoch: 0 })
  const lo = Math.min(...d.yte, ...(view.pred.length ? view.pred : [0]))
  const hi = Math.max(...d.yte, ...(view.pred.length ? view.pred : [0]))
  const check = d.yte.map((y, i) => ({ x: view.pred[i] ?? 0, y }))

  return (
    <>
      <Card title="A small neural network, trained in your browser" sub={`Same task as the regression: flow 7 days ahead at ${s.name}, same days, same unseen years. Inputs: flow today, trend, and time of year.`}>
        <Formula tex={String.raw`\hat y=\sum_{j=1}^{H} v_j\,\tanh\!\Bigl(\sum_i W_{ji}x_i+b_j\Bigr)+c`} />
        <div className="filters">
          <div className="field">
            <span>Hidden units</span>
            <Segmented label="Hidden units" value={hidden} onChange={setHidden} options={[2, 8, 16].map((v) => ({ value: v, label: String(v) }))} />
          </div>
          <button className="primary" onClick={() => setRunning((r) => !r)} disabled={epoch >= EPOCHS}>
            {running ? 'Pause' : epoch ? 'Continue training' : 'Start training'}
          </button>
          <button className="" onClick={reset}>
            Start over
          </button>
        </div>
        <div className="stats">
          <Stat label="Training step" value={`${fmt(epoch)} / ${fmt(EPOCHS)}`} />
          <Stat label="Error, training years" value={last.train.toFixed(3)} note="RMSE in ln units" />
          <Stat label="Error, unseen years" value={last.test.toFixed(3)} note={`linear regression: ${linear.toFixed(3)}`} />
        </div>
        <div className="grid-2">
          <div>
            <h3>Error while it learns</h3>
            <ResponsiveContainer width="100%" height={260}>
              <ComposedChart data={curve} margin={margin}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="epoch" type="number" domain={[0, EPOCHS]} tickFormatter={(v) => fmt(v)} />
                <YAxis width={40} domain={[0.4, 1]} allowDataOverflow tickFormatter={(v) => v.toFixed(1)} />
                <Tooltip formatter={(v, name) => [v.toFixed(3), name]} labelFormatter={(v) => `step ${v}`} />
                <Line dataKey="train" name="Training years" stroke={BLUE} strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line dataKey="test" name="Unseen years" stroke={ORANGE} strokeWidth={2} dot={false} isAnimationActive={false} />
                <ReferenceLine y={linear} stroke={GREEN} strokeDasharray="4 3" label={{ value: 'linear regression', fill: GREEN, fontSize: 11, position: 'insideTopRight' }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div>
            <h3>Predicted vs actual (unseen years)</h3>
            <ResponsiveContainer width="100%" height={260}>
              <ScatterChart margin={margin}>
                <CartesianGrid />
                <XAxis dataKey="x" type="number" domain={[lo, hi]} tickFormatter={flowTick} />
                <YAxis dataKey="y" type="number" domain={[lo, hi]} tickFormatter={flowTick} width={48} />
                <Scatter data={check} fill={ORANGE} fillOpacity={0.55} isAnimationActive={false} />
                <ReferenceLine segment={[{ x: lo, y: lo }, { x: hi, y: hi }]} stroke="#ffffff88" strokeDasharray="4 3" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
        {epoch > 0 && (
          <p>
            Best error on unseen years so far: <strong>{best.test.toFixed(3)}</strong> at step {fmt(best.epoch)}. {last.test > best.test + 0.01 ? 'Training keeps improving but the unseen-years error got worse: the network is starting to memorise (overfitting).' : ''}
          </p>
        )}
      </Card>

      <Card title="How the network learns" sub="It is the regression of the previous tab, with a hidden layer that can bend the curve.">
        <p>
          Training minimises the squared error with <strong>gradient descent</strong>. Backpropagation applies the chain rule to find how each weight changes the error,
          then every weight takes a small step downhill. This page uses the Adam variant, which scales each step by the history of its gradients.
        </p>
        <Formula tex={String.raw`W\leftarrow W-\eta\,\frac{\partial L}{\partial W},\qquad \frac{\partial L}{\partial v_j}=\frac{2}{n}\sum_i(\hat y_i-y_i)\tanh(z_{ij})`} />
        <p>
          A small penalty on the weights (weight decay) is the same as a Gaussian prior on them: maximum likelihood with a gentle push toward simple models.
        </p>
        <ul className="findings">
          <li>
            <strong>2 units</strong> cannot bend much, so it behaves like the regression.
          </li>
          <li>
            <strong>8 units</strong> can capture the seasonal pattern and often gives the lowest error on unseen years.
          </li>
          <li>
            <strong>16 units</strong> has more freedom than ~1,000 days can support: the training error can keep falling while the unseen-years error stops improving or rises.
          </li>
        </ul>
        <p className="muted">
          In the full study, recurrent networks (GRU and LSTM) trained on 86 years beat the linear and additive models but not gradient boosting; see “Research
          questions”. All of them underestimate the highest peaks.
        </p>
      </Card>
    </>
  )
}
