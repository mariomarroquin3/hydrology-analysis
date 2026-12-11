import { useEffect, useRef, useState } from 'react'
import { CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Segmented, fmt } from './common.jsx'
import { attachOrbit } from './gl.js'
import { LANDMARKS, STATUS, createBasin, statusOf, toWorld } from './terrain3d.js'
import { createReach } from './reach3d.js'
import sim from './events.json'
import prob from './prob.json'
import oriente from './series_oriente.json'
import bajolempa from './series_bajolempa.json'
import cerrongrande from './series_cerrongrande.json'
import nuevaconcepcion from './series_nuevaconcepcion.json'
import santaana from './series_santaana.json'
import metapan from './series_metapan.json'
import citala from './series_citala.json'

const SERIES = { citala, metapan, santaana, nuevaconcepcion, cerrongrande, oriente, bajolempa }
const DAY = 86400000
// narrow screens need the camera farther away to fit the whole basin
const home = () => ({ target: [0, 0, 8], yaw: -0.15, pitch: 0.82, dist: window.innerWidth < 700 ? 320 : 205 })
const ICON = { normal: '●', high: '▲', flood: '⚠' }

/** Manning's equation for a wide rectangular channel: depth in metres. */
const depthOf = (q, width, slope, n = 0.035) => Math.pow((n * q) / (width * Math.sqrt(slope)), 0.6)

const dateAt = (start, i) => new Date(Date.parse(start) + i * DAY).toISOString().slice(0, 10)
const longDate = (d) => new Date(d).toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' })

/** Flow and rain at (possibly fractional) day t of an event, or of the hand-made scenario. */
function frameAt(stations, event, t, manual) {
  if (!event) {
    const level = manual / 100
    return {
      q: stations.map((s) => s.median * Math.pow(s.max / s.median, level)),
      rain: sim.rainPoints.map((_, k) => Math.max(0, level * 90 - 8 + ((k * 7) % 5) * 3)),
    }
  }
  const days = event.rain[0].length
  const i = Math.min(Math.floor(t), days - 1)
  const j = Math.min(i + 1, days - 1)
  const f = t - i
  const mix = (a) => a[i] + (a[j] - a[i]) * f
  return { q: stations.map((s) => mix(event.q[s.key])), rain: event.rain.map(mix) }
}

function Badge({ status }) {
  return (
    <span className={`badge ${status}`}>
      {ICON[status]} {STATUS[status].label}
    </span>
  )
}

export default function Simulator({ stations, river, station, setStation }) {
  const [eventKey, setEventKey] = useState('mitch')
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(true)
  const [speed, setSpeed] = useState(2)
  const [manual, setManual] = useState(40)
  const [flying, setFlying] = useState(false)
  const [noWebgl, setNoWebgl] = useState(false)

  const mapCanvas = useRef(null)
  const reachCanvas = useRef(null)
  const labels = useRef({})
  const camera = useRef(home())
  const reachCamera = useRef({ target: [0, 2, 0], yaw: 0.35, pitch: 0.5, dist: 92 })
  const move = useRef(null) // camera animation: a glide or the flight
  const live = useRef({})

  const event = sim.events.find((e) => e.key === eventKey)
  const days = event ? event.rain[0].length : 0
  const p75 = stations.map((s) => prob[s.key].p75)
  const index = stations.findIndex((s) => s.key === station)
  const s = stations[index]
  const now = frameAt(stations, event, t, manual)
  const q = now.q[index]
  const status = statusOf(q, p75[index], s.p95)
  const depth = depthOf(q, s.width, s.slope)
  const bankDepth = depthOf(s.p95, s.width, s.slope)
  const meanRain = now.rain.reduce((a, b) => a + b, 0) / now.rain.length
  const floodCount = stations.filter((x, i) => now.q[i] > x.p95).length

  // the animation loop reads the latest values from here without restarting
  live.current = { event, manual, station, playing, speed, t: live.current.t ?? 0, p75 }

  useEffect(() => {
    const basin = createBasin(mapCanvas.current, { river, stations, rainPoints: sim.rainPoints })
    const reach = createReach(reachCanvas.current)
    if (!basin || !reach) {
      setNoWebgl(true)
      return
    }
    const stopMove = () => {
      move.current = null
      setFlying(false)
    }
    const detachMap = attachOrbit(mapCanvas.current, camera, { onGrab: stopMove })
    const detachReach = attachOrbit(reachCanvas.current, reachCamera, { min: 35, max: 160 })
    let frame
    let previous = null
    let shownAt = 0
    const loop = (ms) => {
      const time = ms / 1000
      const dt = previous == null ? 0 : Math.min(time - previous, 0.1)
      previous = time
      const L = live.current
      if (L.playing && L.event) {
        const end = L.event.rain[0].length - 1
        L.t = L.t >= end ? 0 : Math.min(L.t + dt * L.speed, end)
        if (ms - shownAt > 120) {
          shownAt = ms
          setT(L.t)
        }
      }
      move.current?.(ms)
      const f = frameAt(stations, L.event, L.t, L.manual)
      const project = basin.draw(camera.current, time, { ...f, selected: L.station, p75: L.p75 })
      for (const item of [...stations, ...LANDMARKS]) {
        const key = item.key ?? item.name
        const node = labels.current[key]
        if (!node) continue
        const p = project(toWorld(item.lon, item.lat, item.key ? 5 : 2.2))
        node.style.display = p ? '' : 'none'
        if (p) node.style.transform = `translate(${p[0]}px, ${p[1]}px) translate(-50%, -100%)`
      }
      const i = stations.findIndex((x) => x.key === L.station)
      const st = stations[i]
      const level = depthOf(f.q[i], st.width, st.slope) / depthOf(st.p95, st.width, st.slope)
      reach.draw(reachCamera.current, time, { level })
      frame = requestAnimationFrame(loop)
    }
    frame = requestAnimationFrame(loop)
    return () => {
      cancelAnimationFrame(frame)
      detachMap()
      detachReach()
    }
  }, [])

  const seek = (value) => {
    live.current.t = value
    setT(value)
  }

  const chooseEvent = (key) => {
    setEventKey(key)
    seek(0)
    setPlaying(key !== 'manual')
  }

  /** Smoothly move the camera to a new position. */
  const glide = (to) => {
    const from = { ...camera.current }
    let start = null
    setFlying(false)
    move.current = (ms) => {
      start ??= ms
      const f = Math.min((ms - start) / 1400, 1)
      const e = f * f * (3 - 2 * f)
      const mix = (a, b) => a + (b - a) * e
      camera.current = {
        target: from.target.map((v, i) => mix(v, to.target[i])),
        yaw: mix(from.yaw, to.yaw),
        pitch: mix(from.pitch, to.pitch),
        dist: mix(from.dist, to.dist),
      }
      if (f >= 1) move.current = null
    }
  }

  const visit = (key) => {
    setStation(key)
    const st = stations.find((x) => x.key === key)
    glide({ target: toWorld(st.lon, st.lat), yaw: camera.current.yaw, pitch: 0.62, dist: 55 })
  }

  const fly = () => {
    if (flying) {
      move.current = null
      setFlying(false)
      return
    }
    const c = river.coords
    let start = null
    let yaw = null
    setFlying(true)
    move.current = (ms) => {
      start ??= ms
      const f = Math.min((ms - start) / 60000, 1)
      const x = f * (c.length - 1)
      const i = Math.floor(x)
      const a = c[i]
      const b = c[Math.min(i + 1, c.length - 1)]
      const p = toWorld(a[0] + (b[0] - a[0]) * (x - i), a[1] + (b[1] - a[1]) * (x - i))
      const ahead = toWorld(...c[Math.min(i + 40, c.length - 1)])
      const heading = Math.atan2(ahead[0] - p[0], -(ahead[2] - p[2]))
      const turn = yaw == null ? 0 : Math.atan2(Math.sin(heading - yaw), Math.cos(heading - yaw))
      yaw = yaw == null ? heading : yaw + turn * 0.02
      camera.current = { target: p, yaw, pitch: 0.48, dist: 36 }
      if (f >= 1) {
        move.current = null
        setFlying(false)
      }
    }
  }

  // hydrograph of the selected station for this event, with the model forecast when it is a test year
  const series = SERIES[station]
  const chart = event
    ? event.q[station].map((value, i) => {
        const date = dateAt(event.start, i)
        const k = Math.round((Date.parse(date) - Date.parse(series.start)) / DAY)
        return { day: i, date, flow: value, forecast: k >= 0 ? series.p3[k] : null }
      })
    : []
  const hasForecast = chart.some((r) => r.forecast != null)

  return (
    <div className="sim">
      <div className="sim-bar">
        <label className="field">
          <span>Scenario</span>
          <select value={eventKey} onChange={(e) => chooseEvent(e.target.value)}>
            {sim.events.map((e) => (
              <option key={e.key} value={e.key}>
                {e.name}
              </option>
            ))}
            <option value="manual">What-if: set the river level yourself</option>
          </select>
        </label>
        {event ? (
          <>
            <button className="primary play" onClick={() => setPlaying(!playing)}>
              {playing ? '❚❚ Pause' : '▶ Play'}
            </button>
            <div className="field">
              <span>Days per second</span>
              <Segmented label="Playback speed" value={speed} onChange={setSpeed} options={[1, 2, 5].map((v) => ({ value: v, label: `${v}×` }))} />
            </div>
          </>
        ) : (
          <label className="field grow">
            <span>River level: {manual === 0 ? 'typical day' : manual === 100 ? 'record flood' : `${manual}% of the way to the record`}</span>
            <input type="range" min="0" max="100" value={manual} onChange={(e) => setManual(+e.target.value)} />
          </label>
        )}
        <div className="sim-cam">
          <button onClick={fly}>{flying ? '■ Stop flight' : '✈ Fly the river'}</button>
          <button onClick={() => glide(home())}>⌂ Whole basin</button>
        </div>
      </div>

      <div className="sim-grid">
        <div className="viewport">
          <canvas ref={mapCanvas} aria-label="3D simulation of the Lempa river basin" />
          {noWebgl && <p className="card">The 3D simulator needs WebGL2, which this browser does not provide.</p>}
          {!noWebgl &&
            LANDMARKS.map((m) => (
              <span key={m.name} ref={(n) => (labels.current[m.name] = n)} className={`place ${m.type}`}>
                {m.name}
              </span>
            ))}
          {!noWebgl &&
            stations.map((x, i) => (
              <button
                key={x.key}
                ref={(n) => (labels.current[x.key] = n)}
                className={`marker ${statusOf(now.q[i], p75[i], x.p95)} ${x.key === station ? 'on' : ''}`}
                onClick={() => visit(x.key)}
              >
                {x.name} <b>{fmt(now.q[i])}</b>
              </button>
            ))}
          <div className="hud">
            <div className="hud-label">{event ? event.name : 'Hypothetical scenario'}</div>
            <div className="hud-date">{event ? longDate(dateAt(event.start, Math.floor(t))) : 'What-if'}</div>
            <div className="hud-row">
              <span>
                <b>{fmt(meanRain)}</b> mm/day rain
              </span>
              <span>
                <b>
                  {floodCount}/{stations.length}
                </b>{' '}
                in flood
              </span>
            </div>
          </div>
          <div className="legend">
            <i className="ramp" /> River colour: low → flood
            <span>Drag to rotate · Shift-drag to move · Scroll to zoom</span>
          </div>
        </div>

        <aside className="panel">
          <div className="panel-head">
            <div>
              <h2>{s.name}</h2>
              <div className="muted">
                km {fmt(s.km)} · {s.desc}
              </div>
            </div>
            <Badge status={status} />
          </div>
          <div className="readouts">
            <div>
              <span>Flow</span>
              <b>{fmt(q)}</b>
              <small>m³/s</small>
            </div>
            <div>
              <span>Depth (estimate)</span>
              <b>{fmt(depth, 1)}</b>
              <small>m</small>
            </div>
            <div>
              <span>Of flood level</span>
              <b>{fmt((q / s.p95) * 100)}</b>
              <small>%</small>
            </div>
          </div>
          <div className="meter" role="img" aria-label={`Flow is ${fmt((q / s.p95) * 100)} percent of flood level`}>
            <div style={{ width: `${Math.min(q / s.p95 / 2, 1) * 100}%`, background: STATUS[status].color }} />
            <i style={{ left: '50%' }} />
          </div>
          <canvas ref={reachCanvas} className="reach" aria-label="3D model of the river channel and its water level" />
          <p className="muted">
            Channel model: water spills over the banks above the flood threshold. Shape, houses and trees are illustrative, not surveyed.
          </p>
        </aside>
      </div>

      {event && (
        <div className="timeline card">
          <div className="timeline-head">
            <h2>Hydrograph at {s.name}</h2>
            <span className="muted">
              <i className="key flow" /> Simulated flow
              {hasForecast && (
                <>
                  <i className="key forecast" /> Model forecast made 3 days earlier
                </>
              )}
              <i className="key limit" /> Flood threshold
            </span>
          </div>
          <ResponsiveContainer width="100%" height={170}>
            <ComposedChart data={chart} margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="day" type="number" domain={[0, days - 1]} tickFormatter={(i) => dateAt(event.start, i).slice(5)} />
              <YAxis width={52} />
              <Tooltip labelFormatter={(i) => longDate(dateAt(event.start, i))} formatter={(v) => `${fmt(v)} m³/s`} />
              <ReferenceLine y={s.p95} stroke="#ff5a52" strokeDasharray="5 4" />
              <ReferenceLine x={t} stroke="#ffffff" strokeWidth={2} />
              <Line dataKey="flow" name="Simulated flow" stroke="#35c4f0" strokeWidth={2} dot={false} isAnimationActive={false} />
              {hasForecast && <Line dataKey="forecast" name="Forecast" stroke="#f5b02e" strokeWidth={2} dot={false} isAnimationActive={false} />}
            </ComposedChart>
          </ResponsiveContainer>
          <input
            className="scrub"
            type="range"
            min="0"
            max={days - 1}
            step="0.1"
            value={t}
            aria-label="Day of the event"
            onChange={(e) => {
              setPlaying(false)
              seek(+e.target.value)
            }}
          />
        </div>
      )}

      <div className="gauges">
        {stations.map((x, i) => {
          const st = statusOf(now.q[i], p75[i], x.p95)
          return (
            <button key={x.key} className={`gauge ${x.key === station ? 'on' : ''}`} onClick={() => visit(x.key)}>
              <span>{x.name}</span>
              <b>
                {fmt(now.q[i])} <small>m³/s</small>
              </b>
              <Badge status={st} />
            </button>
          )
        })}
      </div>
      <p className="warning">
        ⚠ This is a replay of model data (GEOGloWS flow, ERA5 rain), not measurements or a flood forecast service. Depth is a rough estimate. Dam
        and town positions are approximate and dams are not simulated.
      </p>
    </div>
  )
}
