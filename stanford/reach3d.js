// A 3D model of one river reach: channel, banks, water level, houses, trees and a depth staff.
import { builder, createEngine } from './gl.js'

const HALF = 34 // model half-width and half-length
const BOTTOM = 7 // half-width of the river bed
const TOP = 12 // half-width at the top of the banks
const BANK = 4.5 // model height of the banks; one bankfull depth

const meander = (z) => Math.sin(z * 0.075) * 4
const ground = (x, z) => {
  const d = Math.abs(x - meander(z))
  if (d <= BOTTOM) return 0
  if (d < TOP) return (BANK * (d - BOTTOM)) / (TOP - BOTTOM)
  return BANK + (d - TOP) * 0.07 + Math.sin(x * 0.4) * Math.cos(z * 0.33) * 0.18
}

function groundData() {
  const b = builder()
  const step = 1.7
  const n = Math.round((HALF * 2) / step)
  const v = (i, j) => {
    const x = -HALF + i * step
    const z = -HALF + j * step
    return [x, ground(x, z), z]
  }
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const [x, y, z] = v(i, j)
      const d = Math.abs(x - meander(z))
      const shade = ((i * 7 + j * 13) % 5) * 0.012
      const color = d < BOTTOM + 0.5 ? [0.36 + shade, 0.29, 0.2] : y < BANK - 0.1 ? [0.5 + shade, 0.4, 0.27] : [0.22 + shade, 0.42 + shade, 0.24]
      b.quad(v(i, j), v(i, j + 1), v(i + 1, j + 1), v(i + 1, j), color)
    }
  }
  // cut faces of the block
  const soil = [0.2, 0.15, 0.11]
  for (let i = 0; i < n; i++) {
    for (const j of [0, n]) {
      const a = v(i, j)
      const c = v(i + 1, j)
      b.quad(a, c, [c[0], -4, c[2]], [a[0], -4, a[2]], soil)
      const p = v(j, i)
      const q = v(j, i + 1)
      b.quad(p, q, [q[0], -4, q[2]], [p[0], -4, p[2]], soil)
    }
  }
  return b.data()
}

function sceneryData() {
  const b = builder()
  const place = (k, spread) => {
    const side = k % 2 ? 1 : -1
    const z = -HALF + 4 + ((k * 23) % (HALF * 2 - 8))
    const x = meander(z) + side * (TOP + 3 + ((k * 17) % spread))
    return Math.abs(x) < HALF - 2 ? [x, ground(x, z), z] : null
  }
  for (let k = 0; k < 44; k++) {
    const p = place(k + 3, 19)
    if (!p) continue
    const [x, y, z] = p
    b.box([x, y, z], [0.35, 1, 0.35], [0.35, 0.23, 0.13])
    const top = [x, y + 3.2 + (k % 3) * 0.4, z]
    const ring = Array.from({ length: 6 }, (_, i) => [x + Math.cos((i / 6) * 6.283) * 1.1, y + 0.9, z + Math.sin((i / 6) * 6.283) * 1.1])
    ring.forEach((a, i) => b.tri(a, ring[(i + 1) % 6], top, [0.12, 0.36 + (k % 4) * 0.03, 0.18]))
  }
  for (let k = 0; k < 9; k++) {
    const p = place(k * 5 + 1, 9)
    if (!p) continue
    const [x, y, z] = p
    const wall = [[0.92, 0.9, 0.84], [0.86, 0.74, 0.55], [0.7, 0.82, 0.88]][k % 3]
    b.box([x, y, z], [2.6, 1.7, 2], wall)
    const roof = [0.72, 0.28, 0.2]
    const r1 = [x - 1.45, y + 2.75, z]
    const r2 = [x + 1.45, y + 2.75, z]
    b.quad([x - 1.45, y + 1.7, z - 1.2], [x + 1.45, y + 1.7, z - 1.2], r2, r1, roof)
    b.quad([x - 1.45, y + 1.7, z + 1.2], [x + 1.45, y + 1.7, z + 1.2], r2, r1, roof)
    b.box([x, y, z + 1.02], [0.6, 1.1, 0.08], [0.25, 0.18, 0.12])
  }
  // depth staff standing in the middle of the channel
  const x = meander(12) - 3
  for (let k = 0; k < 14; k++) b.box([x, k * 0.75, 12], [0.4, 0.75, 0.4], k % 2 ? [0.95, 0.95, 0.95] : [0.9, 0.2, 0.18])
  return b.data()
}

function waterData() {
  const nx = 56
  const nz = 56
  const pos = []
  const nor = []
  const col = []
  const idx = []
  for (let j = 0; j <= nz; j++) {
    for (let i = 0; i <= nx; i++) {
      pos.push(((i / nx) * 2 - 1) * (HALF - 0.05), 0, ((j / nz) * 2 - 1) * (HALF - 0.05))
      nor.push(0.07, 1, 0)
      col.push(0.12, 0.5, 0.78)
      if (i < nx && j < nz) {
        const a = j * (nx + 1) + i
        idx.push(a, a + nx + 1, a + 1, a + 1, a + nx + 1, a + nx + 2)
      }
    }
  }
  return { pos: new Float32Array(pos), nor: new Float32Array(nor), col: new Float32Array(col), idx: new Uint32Array(idx) }
}

/** draw(camera, time, { level }) where level is water depth / bankfull depth. */
export function createReach(canvas) {
  const engine = createEngine(canvas)
  if (!engine) return null
  const land = engine.mesh(groundData())
  const scenery = engine.mesh(sceneryData())
  const flat = waterData()
  const water = engine.mesh(flat, { mode: 1 })
  const N = 150
  const foamPos = new Float32Array(N * 3)
  const foam = engine.mesh({ pos: foamPos, col: new Float32Array(N * 3).fill(0.93) }, { mode: 3, primitive: 'POINTS', size: 0.55 })
  const travel = Float32Array.from({ length: N }, (_, i) => (i * 0.618) % 1)
  let last = null
  let shown = null

  return {
    draw(camera, time, { level }) {
      const dt = last == null ? 0 : Math.min(time - last, 0.1)
      last = time
      // above the banks the rise is drawn at half scale, so the houses stay readable
      const target = Math.min(level > 1 ? 1 + (level - 1) * 0.45 : level, 1.9) * BANK
      shown = shown == null ? target : shown + (target - shown) * Math.min(dt * 5, 1)
      engine.begin(camera, { sky: [0.06, 0.11, 0.18], time, fog: 110 })
      land.draw()
      scenery.draw()
      const pos = flat.pos.slice()
      for (let i = 1; i < pos.length; i += 3) pos[i] = Math.max(shown, 0.12)
      water.update({ pos })
      water.draw()
      const speed = 0.04 + Math.min(level, 2) * 0.12
      for (let i = 0; i < N; i++) {
        travel[i] = (travel[i] + dt * speed * (0.8 + (i % 5) * 0.1)) % 1
        const z = -HALF + travel[i] * HALF * 2
        const across = (((i * 37) % 101) / 101 - 0.5) * 2 * (BOTTOM + Math.min(shown / BANK, 1) * (TOP - BOTTOM) - 0.8)
        foamPos.set([meander(z) + across, shown + 0.3, z], i * 3)
      }
      foam.update({ pos: foamPos })
      foam.draw()
    },
  }
}
