// Small numerical helpers for the probability page: maximum likelihood, least squares and a tiny neural network.
// Everything runs in the browser, on the data bundled with the app.

export function rng(seed) {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = s
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const gauss = (rand) => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand())

export const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length
export const sd = (v) => {
  const m = mean(v)
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length)
}

// ---------- distributions ----------
export const normalPdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI))

// error function (Abramowitz-Stegun 7.1.26), good to about 1e-7
const erf = (x) => {
  const t = 1 / (1 + 0.3275911 * Math.abs(x))
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)
  return x >= 0 ? y : -y
}
export const normalCdf = (x, m, s) => 0.5 * (1 + erf((x - m) / (s * Math.SQRT2)))

export const gumbelLogLik = (x, mu, beta) => x.reduce((a, v) => a - Math.log(beta) - (v - mu) / beta - Math.exp(-(v - mu) / beta), 0)

/** For a given beta the best mu has a closed form, so the likelihood can be traced along beta alone. */
export function gumbelProfile(x, beta) {
  const lo = Math.min(...x)
  const mu = lo - beta * Math.log(mean(x.map((v) => Math.exp(-(v - lo) / beta))))
  return { mu, ll: gumbelLogLik(x, mu, beta) }
}

/** Maximum likelihood fit of a Gumbel distribution (golden-section search over beta). */
export function gumbelMle(x) {
  const s = sd(x)
  let a = s * 0.1
  let b = s * 3
  const phi = (Math.sqrt(5) - 1) / 2
  for (let i = 0; i < 80; i++) {
    const c = b - phi * (b - a)
    const d = a + phi * (b - a)
    if (gumbelProfile(x, c).ll > gumbelProfile(x, d).ll) b = d
    else a = c
  }
  const beta = (a + b) / 2
  return { beta, mu: gumbelProfile(x, beta).mu, ll: gumbelProfile(x, beta).ll }
}

/** Method of moments, for comparison. */
export function gumbelMoments(x) {
  const m = mean(x)
  const s = Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / (x.length - 1))
  const beta = (s * Math.sqrt(6)) / Math.PI
  return { mu: m - 0.5772 * beta, beta }
}

const logFactorial = (k) => {
  let r = 0
  for (let i = 2; i <= k; i++) r += Math.log(i)
  return r
}
export const poissonPmf = (k, lambda) => Math.exp(k * Math.log(lambda) - lambda - logFactorial(k))

// ---------- least squares ----------
function solve(A, b) {
  const n = b.length
  const M = A.map((row, i) => [...row, b[i]])
  for (let i = 0; i < n; i++) {
    let p = i
    for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r
    ;[M[i], M[p]] = [M[p], M[i]]
    for (let r = i + 1; r < n; r++) {
      const f = M[r][i] / M[i][i]
      for (let c = i; c <= n; c++) M[r][c] -= f * M[i][c]
    }
  }
  const x = Array(n).fill(0)
  for (let i = n - 1; i >= 0; i--) {
    let s = M[i][n]
    for (let c = i + 1; c < n; c++) s -= M[i][c] * x[c]
    x[i] = s / M[i][i]
  }
  return x
}

/** Ordinary least squares through the normal equations (X'X) w = X'y. The first weight is the intercept. */
export function ols(X, y) {
  const A = X.map((r) => [1, ...r])
  const k = A[0].length
  const XtX = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => A.reduce((s, r) => s + r[i] * r[j], 0) + (i === j && i > 0 ? 1e-9 : 0)))
  const Xty = Array.from({ length: k }, (_, i) => A.reduce((s, r, n) => s + r[i] * y[n], 0))
  return solve(XtX, Xty)
}
export const linPredict = (w, x) => w[0] + x.reduce((s, v, i) => s + w[i + 1] * v, 0)

export const rmse = (pred, y) => Math.sqrt(pred.reduce((s, p, i) => s + (p - y[i]) ** 2, 0) / y.length)
export const r2 = (pred, y) => {
  const m = mean(y)
  return 1 - pred.reduce((s, p, i) => s + (p - y[i]) ** 2, 0) / y.reduce((s, v) => s + (v - m) ** 2, 0)
}

/** Features of a sampled day: [year, day of year, ln flow today, ln flow 3 days ago, ln flow 7 days later]. */
export const FEATURES = [
  { key: 'q', label: 'Flow today', pick: (r) => [r[2]] },
  { key: 'trend', label: '+ trend (today vs 3 days ago)', pick: (r) => [r[2], r[2] - r[3]] },
  { key: 'season', label: '+ time of year', pick: (r) => [r[2], r[2] - r[3], Math.sin((2 * Math.PI * r[1]) / 365), Math.cos((2 * Math.PI * r[1]) / 365)] },
]

// ---------- a one-hidden-layer neural network ----------
export function makeNet(inputs, hidden, seed = 7) {
  const rand = rng(seed)
  const W1 = Array.from({ length: hidden }, () => Array.from({ length: inputs }, () => gauss(rand) * Math.sqrt(1 / inputs)))
  const b1 = Array(hidden).fill(0)
  const W2 = Array.from({ length: hidden }, () => gauss(rand) * Math.sqrt(1 / hidden))
  const params = { W1, b1, W2, b2: 0 }
  const zero = () => ({ W1: W1.map((r) => r.map(() => 0)), b1: b1.map(() => 0), W2: W2.map(() => 0), b2: 0 })
  return { params, m: zero(), v: zero(), t: 0 }
}

export function netForward(p, x) {
  const h = p.W1.map((row, j) => Math.tanh(row.reduce((s, w, i) => s + w * x[i], p.b1[j])))
  return { h, out: h.reduce((s, v, j) => s + v * p.W2[j], p.b2) }
}

/** One full-batch step of Adam on the squared error. Returns the mean squared error before the step. */
export function netStep(net, X, y, lr = 0.01, decay = 1e-3) {
  const p = net.params
  const n = X.length
  const g = { W1: p.W1.map((r) => r.map(() => 0)), b1: p.b1.map(() => 0), W2: p.W2.map(() => 0), b2: 0 }
  let loss = 0
  for (let k = 0; k < n; k++) {
    const { h, out } = netForward(p, X[k])
    const err = out - y[k]
    loss += err * err
    const d = (2 * err) / n
    g.b2 += d
    for (let j = 0; j < h.length; j++) {
      g.W2[j] += d * h[j]
      const dh = d * p.W2[j] * (1 - h[j] * h[j])
      g.b1[j] += dh
      for (let i = 0; i < X[k].length; i++) g.W1[j][i] += dh * X[k][i]
    }
  }
  net.t += 1
  const b1c = 1 - 0.9 ** net.t
  const b2c = 1 - 0.999 ** net.t
  const upd = (get, set) => {
    const grad = get(g)
    const mm = (get(net.m) * 0.9) + 0.1 * grad
    const vv = (get(net.v) * 0.999) + 0.001 * grad * grad
    set(net.m, mm)
    set(net.v, vv)
    return (mm / b1c) / (Math.sqrt(vv / b2c) + 1e-8)
  }
  for (let j = 0; j < p.W2.length; j++) {
    p.W2[j] -= lr * (upd((o) => o.W2[j], (o, v) => (o.W2[j] = v)) + decay * p.W2[j])
    p.b1[j] -= lr * upd((o) => o.b1[j], (o, v) => (o.b1[j] = v))
    for (let i = 0; i < p.W1[j].length; i++) p.W1[j][i] -= lr * (upd((o) => o.W1[j][i], (o, v) => (o.W1[j][i] = v)) + decay * p.W1[j][i])
  }
  p.b2 -= lr * upd((o) => o.b2, (o, v) => (o.b2 = v))
  return loss / n
}
