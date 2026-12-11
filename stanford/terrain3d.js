// The 3D basin: terrain, sea, river, rain, flowing water, gauge columns, dams and towns.
import terrain from './terrain.json'
import { builder, createEngine } from './gl.js'

const { west, east, south, north, cols, rows, h } = terrain
const KM_PER_DEG = 111
const lonScale = Math.cos(((south + north) / 2) * (Math.PI / 180))
export const WIDTH = (east - west) * KM_PER_DEG * lonScale // km
export const DEPTH = (north - south) * KM_PER_DEG // km
const EXAGGERATION = 4

const elevation = (col, row) => h[row * cols + col]

/** Height in world units (km, exaggerated) at any lon/lat, by bilinear interpolation. */
export function heightAt(lon, lat) {
  const x = Math.min(Math.max(((lon - west) / (east - west)) * (cols - 1), 0), cols - 1.001)
  const y = Math.min(Math.max(((north - lat) / (north - south)) * (rows - 1), 0), rows - 1.001)
  const i = Math.floor(x)
  const j = Math.floor(y)
  const fx = x - i
  const fy = y - j
  const top = elevation(i, j) * (1 - fx) + elevation(i + 1, j) * fx
  const bottom = elevation(i, j + 1) * (1 - fx) + elevation(i + 1, j + 1) * fx
  return ((top * (1 - fy) + bottom * fy) / 1000) * EXAGGERATION
}

/** lon/lat -> world coordinates: x east, y up, z south. */
export const toWorld = (lon, lat, lift = 0) => [
  ((lon - west) / (east - west) - 0.5) * WIDTH,
  heightAt(lon, lat) + lift,
  ((north - lat) / (north - south) - 0.5) * DEPTH,
]

/** Approximate positions, for orientation only. */
export const LANDMARKS = [
  { name: 'Guajoyo dam', lon: -89.47, lat: 14.23, type: 'dam' },
  { name: 'Cerrón Grande dam', lon: -88.9, lat: 13.94, type: 'dam' },
  { name: '5 de Noviembre dam', lon: -88.76, lat: 13.99, type: 'dam' },
  { name: '15 de Septiembre dam', lon: -88.55, lat: 13.62, type: 'dam' },
  { name: 'San Salvador', lon: -89.19, lat: 13.69, type: 'town' },
  { name: 'Santa Ana', lon: -89.56, lat: 13.99, type: 'town' },
  { name: 'San Vicente', lon: -88.78, lat: 13.64, type: 'town' },
  { name: 'Usulután', lon: -88.45, lat: 13.345, type: 'town' },
]

export const STATUS = {
  normal: { label: 'Normal', color: '#35c4f0', rgb: [0.21, 0.77, 0.94] },
  high: { label: 'High', color: '#f5b02e', rgb: [0.96, 0.69, 0.18] },
  flood: { label: 'Flood', color: '#ff5a52', rgb: [1, 0.35, 0.32] },
}
export const statusOf = (q, p75, p95) => (q > p95 ? 'flood' : q > p75 ? 'high' : 'normal')

const RAMP = [
  [0, [36, 82, 66]],
  [250, [58, 102, 72]],
  [600, [104, 116, 80]],
  [1100, [128, 104, 80]],
  [1800, [120, 106, 102]],
  [2800, [214, 218, 222]],
]

function colorOf(m) {
  if (m <= 0) return [14, 38, 58]
  const k = RAMP.findIndex(([top]) => m <= top)
  if (k <= 0) return RAMP[k === 0 ? 0 : RAMP.length - 1][1]
  const [a, ca] = RAMP[k - 1]
  const [b, cb] = RAMP[k]
  const t = (m - a) / (b - a)
  return ca.map((v, i) => v + (cb[i] - v) * t)
}

function terrainData() {
  const pos = new Float32Array(cols * rows * 3)
  const nor = new Float32Array(cols * rows * 3)
  const col = new Float32Array(cols * rows * 3)
  const dx = WIDTH / (cols - 1)
  const dz = DEPTH / (rows - 1)
  const y = (i, j) => (elevation(Math.min(Math.max(i, 0), cols - 1), Math.min(Math.max(j, 0), rows - 1)) / 1000) * EXAGGERATION
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < cols; i++) {
      const k = (j * cols + i) * 3
      pos.set([i * dx - WIDTH / 2, y(i, j), j * dz - DEPTH / 2], k)
      const n = [(y(i - 1, j) - y(i + 1, j)) / (2 * dx), 1, (y(i, j - 1) - y(i, j + 1)) / (2 * dz)]
      const len = Math.hypot(...n)
      nor.set(n.map((v) => v / len), k)
      col.set(colorOf(elevation(i, j)).map((v) => v / 255), k)
    }
  }
  const idx = new Uint32Array((cols - 1) * (rows - 1) * 6)
  let n = 0
  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < cols - 1; i++) {
      const a = j * cols + i
      idx.set([a, a + cols, a + 1, a + 1, a + cols, a + cols + 1], n)
      n += 6
    }
  }
  return { pos, nor, col, idx }
}

/** Dark side walls and floor, so the terrain reads as a solid block. */
function baseData() {
  const b = builder()
  const floor = -5
  const color = [0.07, 0.12, 0.18]
  const edge = (count, point) => {
    for (let i = 0; i < count - 1; i++) {
      const a = point(i)
      const c = point(i + 1)
      b.quad(a, c, [c[0], floor, c[2]], [a[0], floor, a[2]], color)
    }
  }
  const at = (i, j) => [(i / (cols - 1) - 0.5) * WIDTH, (elevation(i, j) / 1000) * EXAGGERATION, (j / (rows - 1) - 0.5) * DEPTH]
  edge(cols, (i) => at(i, 0))
  edge(cols, (i) => at(i, rows - 1))
  edge(rows, (j) => at(0, j))
  edge(rows, (j) => at(cols - 1, j))
  return b.data()
}

function seaData() {
  const n = 60
  const pos = []
  const nor = []
  const col = []
  const idx = []
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      pos.push((i / n - 0.5) * WIDTH, 0.06, (j / n - 0.5) * DEPTH)
      nor.push(0, 1, 0) // normal.x carries the wave height; the open sea stays flat at this scale
      col.push(0.07, 0.27, 0.42)
      if (i < n && j < n) {
        const a = j * (n + 1) + i
        idx.push(a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2)
      }
    }
  }
  return { pos: new Float32Array(pos), nor: new Float32Array(nor), col: new Float32Array(col), idx: new Uint32Array(idx) }
}

function landmarkData() {
  const b = builder()
  for (const m of LANDMARKS) {
    const [x, y, z] = toWorld(m.lon, m.lat)
    if (m.type === 'dam') {
      b.box([x, y - 0.5, z], [4.2, 2.1, 0.8], [0.82, 0.84, 0.86], 0.7)
      for (const s of [-1.3, 0, 1.3]) b.box([x + s * 0.76, y + 1.6, z + s * 0.64], [0.45, 0.65, 1], [0.55, 0.58, 0.62], 0.7)
    } else {
      for (let k = 0; k < 14; k++) {
        const a = k * 2.4
        const r = 0.45 * Math.sqrt(k)
        const px = x + Math.cos(a) * r
        const pz = z + Math.sin(a) * r
        b.box([px, y - 0.2, pz], [0.45, 0.6 + ((k * 7) % 5) * 0.22, 0.45], [0.95, 0.86, 0.62], a)
      }
    }
  }
  return b.data()
}

const km = (a, b) => Math.hypot((a[0] - b[0]) * KM_PER_DEG * lonScale, (a[1] - b[1]) * KM_PER_DEG)

/**
 * Builds the basin scene.
 * draw(camera, time, state) where state = { q: [flow per station], rain: [mm per rain point], selected }.
 */
export function createBasin(canvas, { river, stations, rainPoints }) {
  const engine = createEngine(canvas)
  if (!engine) return null
  const still = [engine.mesh(terrainData()), engine.mesh(baseData()), engine.mesh(landmarkData())]
  const sea = engine.mesh(seaData(), { mode: 1 })

  // river centre line, densified, with its distance from the source
  const line = []
  const c = river.coords
  for (let i = 0; i < c.length - 1; i++) {
    for (let s = 0; s < 3; s++) line.push([c[i][0] + ((c[i + 1][0] - c[i][0]) * s) / 3, c[i][1] + ((c[i + 1][1] - c[i][1]) * s) / 3])
  }
  line.push(c.at(-1))
  const dist = [0]
  for (let i = 1; i < line.length; i++) dist.push(dist[i - 1] + km(line[i - 1], line[i]))
  const scale = stations.at(-1).km / dist.at(-1)
  const centre = line.map((p) => toWorld(p[0], p[1], 0.3))
  const side = line.map((_, i) => {
    const a = centre[Math.max(i - 1, 0)]
    const b = centre[Math.min(i + 1, line.length - 1)]
    const len = Math.hypot(b[0] - a[0], b[2] - a[2]) || 1
    return [-(b[2] - a[2]) / len, (b[0] - a[0]) / len]
  })
  // which two stations surround each river point, and how far between them
  const blend = line.map((_, i) => {
    const d = dist[i] * scale
    const next = stations.findIndex((s) => s.km >= d)
    if (next === 0) return [0, 0, 0]
    if (next < 0) return [stations.length - 1, stations.length - 1, 0]
    return [next - 1, next, (d - stations[next - 1].km) / (stations[next].km - stations[next - 1].km)]
  })

  const n = line.length
  const ribbonIdx = new Uint32Array((n - 1) * 6)
  for (let i = 0; i < n - 1; i++) ribbonIdx.set([2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 2, 2 * i + 1, 2 * i + 3], i * 6)
  const ribbonPos = new Float32Array(n * 6)
  const ribbonCol = new Float32Array(n * 6)
  const up = new Float32Array(n * 6).map((_, i) => (i % 3 === 1 ? 1 : 0))
  const ribbon = engine.mesh({ pos: ribbonPos, nor: up, col: ribbonCol, idx: ribbonIdx }, { mode: 2 })

  const DROPS = 240
  const rain = engine.mesh({ pos: new Float32Array(3), col: new Float32Array(3) }, { mode: 4, primitive: 'LINES' })
  const FLOW = 320
  const flowPos = new Float32Array(FLOW * 3)
  const flowT = Float32Array.from({ length: FLOW }, (_, i) => i / FLOW)
  const flow = engine.mesh({ pos: flowPos, col: new Float32Array(FLOW * 3).fill(0.95) }, { mode: 3, primitive: 'POINTS', size: 0.9 })
  const columns = engine.mesh(builder().data(), { mode: 0 })

  const colorFor = (ratio) => {
    // ratio = flow / flood threshold
    const stops = [
      [0, [0.12, 0.5, 0.95]],
      [0.45, [0.22, 0.82, 0.98]],
      [0.8, [0.98, 0.74, 0.18]],
      [1.2, [1, 0.33, 0.3]],
    ]
    const k = stops.findIndex(([s]) => ratio <= s)
    if (k < 0) return stops.at(-1)[1]
    if (k === 0) return stops[0][1]
    const t = (ratio - stops[k - 1][0]) / (stops[k][0] - stops[k - 1][0])
    return stops[k - 1][1].map((v, i) => v + (stops[k][1][i] - v) * t)
  }

  let last = null

  return {
    draw(camera, time, state) {
      const dt = last == null ? 0 : Math.min(time - last, 0.1)
      last = time
      const ratio = state.q.map((q, i) => q / stations[i].p95)
      const meanRain = state.rain.reduce((a, b) => a + b, 0) / state.rain.length
      const storm = Math.min(meanRain / 45, 1)
      const sky = [0.035 + storm * 0.07, 0.07 + storm * 0.07, 0.12 + storm * 0.07]
      const project = engine.begin(camera, { sky, time, dim: 1.05 - storm * 0.28, contour: 1.2, fog: Math.max(camera.dist * 1.15, 90) })
      still.forEach((m) => m.draw())
      sea.draw()

      // river: wider and warmer where the flow is closer to flood level
      const zoom = Math.min(Math.max(camera.dist / 120, 0.4), 1.4)
      for (let i = 0; i < n; i++) {
        const [a, b, t] = blend[i]
        const r = ratio[a] + (ratio[b] - ratio[a]) * t
        const flowHere = state.q[a] + (state.q[b] - state.q[a]) * t
        const half = (0.2 + Math.min(Math.sqrt(flowHere) / 70, 1.3)) * zoom
        const p = centre[i]
        ribbonPos.set([p[0] + side[i][0] * half, p[1], p[2] + side[i][1] * half, p[0] - side[i][0] * half, p[1], p[2] - side[i][1] * half], i * 6)
        const rgb = colorFor(r)
        ribbonCol.set(rgb, i * 6)
        ribbonCol.set(rgb, i * 6 + 3)
      }
      ribbon.update({ pos: ribbonPos, col: ribbonCol })
      ribbon.draw()

      // bright particles that drift downstream, faster when the river is fuller
      for (let k = 0; k < FLOW; k++) {
        const i = Math.min(Math.floor(flowT[k] * (n - 1)), n - 2)
        const [a] = blend[i]
        flowT[k] = (flowT[k] + dt * (0.008 + 0.03 * Math.min(Math.sqrt(ratio[a]), 1.6))) % 1
        const f = flowT[k] * (n - 1) - i
        const p = centre[i]
        const q = centre[i + 1]
        flowPos.set([p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f + 0.15, p[2] + (q[2] - p[2]) * f], k * 3)
      }
      flow.update({ pos: flowPos })
      flow.draw()

      // one gauge column per station
      const b = builder()
      stations.forEach((s, i) => {
        const [x, y, z] = toWorld(s.lon, s.lat)
        const height = 1.5 + Math.min(ratio[i], 4) * 3.2
        const key = statusOf(state.q[i], state.p75[i], s.p95)
        const w = s.key === state.selected ? 1.25 : 0.7
        b.box([x, y, z], [w * zoom, height, w * zoom], STATUS[key].rgb, 0.78)
        if (s.key === state.selected) {
          const pulse = 2.2 + Math.sin(time * 3) * 0.35
          for (let k = 0; k < 24; k++) {
            const a = (k / 24) * Math.PI * 2 + time * 0.4
            b.box([x + Math.cos(a) * pulse * zoom, y + 0.5, z + Math.sin(a) * pulse * zoom], [0.3 * zoom, 0.12, 0.3 * zoom], [1, 1, 1], a)
          }
        }
      })
      columns.update(b.data())
      columns.draw()

      // rain falling around each rainfall data point, as dense as the measured amount
      const drops = []
      rainPoints.forEach(([lat, lon], k) => {
        const count = Math.round(Math.min(state.rain[k] / 60, 1) * DROPS)
        if (!count) return
        const [x, y, z] = toWorld(lon, lat)
        for (let d = 0; d < count; d++) {
          const a = d * 2.39996 + k
          const r = 13 * Math.sqrt((d + 0.5) / DROPS)
          const fall = (time * (0.9 + ((d * 13) % 7) / 20) + ((d * 37) % 101) / 101) % 1
          const px = x + Math.cos(a) * r
          const pz = z + Math.sin(a) * r
          const py = y + 15 * (1 - fall)
          drops.push(px, py, pz, px - 0.3, py + 2, pz)
        }
      })
      const dropCol = new Float32Array(drops.length)
      for (let i = 0; i < dropCol.length; i += 3) dropCol.set([0.68, 0.82, 1], i)
      rain.update({ pos: new Float32Array(drops), col: dropCol })
      rain.draw()
      return project
    },
  }
}
