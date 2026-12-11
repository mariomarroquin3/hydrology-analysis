import { useEffect, useRef, useState } from 'react'
import { LngLatBounds, Map, Marker, NavigationControl, setWorkerUrl } from 'maplibre-gl'
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import 'maplibre-gl/dist/maplibre-gl.css'
import { Segmented, fmt } from '../common.jsx'

setWorkerUrl(workerUrl)

const STYLE = {
  version: 8,
  sources: {
    satellite: {
      type: 'raster',
      tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
      tileSize: 256,
      maxzoom: 17,
      attribution: 'Imagery © Esri, Maxar, Earthstar Geographics',
    },
    dem: {
      type: 'raster-dem',
      tiles: ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'],
      tileSize: 256,
      maxzoom: 13,
      encoding: 'terrarium',
      attribution: 'Terrain: Mapzen / AWS Open Data',
    },
  },
  layers: [{ id: 'satellite', type: 'raster', source: 'satellite' }],
}

const SCENARIOS = [
  { value: 'median', label: 'Typical day' },
  { value: 'latest', label: 'Latest' },
  { value: 'p95', label: 'Flood (P95)' },
  { value: 'max', label: 'Record' },
]

/** Manning's equation for a wide rectangular channel: depth in metres. */
const depthOf = (q, width, slope, n) => Math.pow((n * q) / (width * Math.sqrt(slope)), 0.6)

const flowOf = (s, scenario) => (scenario === 'latest' ? s.lastQ : s[scenario])

function CrossSection({ depth, maxDepth, width }) {
  const bed = 130
  const water = (Math.min(depth, maxDepth) / maxDepth) * 100
  return (
    <svg viewBox="0 0 300 160" role="img" aria-label={`Channel cross section, estimated water depth ${fmt(depth, 1)} metres`}>
      <path d={`M0 20 L40 20 L60 ${bed} L240 ${bed} L260 20 L300 20 L300 160 L0 160 Z`} fill="#a98d6b" />
      <path
        d={`M${60 - (water / 110) * 20} ${bed - water} L${240 + (water / 110) * 20} ${bed - water} L240 ${bed} L60 ${bed} Z`}
        fill="#257de0"
        opacity="0.85"
      />
      <text x="150" y={Math.max(14, bed - water - 6)} textAnchor="middle" className="svg-label">
        ≈ {fmt(depth, 1)} m deep
      </text>
      <text x="150" y="150" textAnchor="middle" className="svg-label inverse">
        channel ≈ {fmt(width)} m wide (assumed)
      </text>
    </svg>
  )
}

export default function River3D({ stations, river, station, setStation, go }) {
  const el = useRef(null)
  const map = useRef(null)
  const markers = useRef({})
  const flight = useRef(null)
  const [flying, setFlying] = useState(false)
  const [scenario, setScenario] = useState('median')
  const [roughness, setRoughness] = useState(0.035)
  const [mapError, setMapError] = useState(null)

  const s = stations.find((x) => x.key === station)
  const q = flowOf(s, scenario)
  const depth = depthOf(q, s.width, s.slope, roughness)
  const maxDepth = depthOf(s.max, s.width, s.slope, roughness) * 1.05

  const stopFlight = () => {
    cancelAnimationFrame(flight.current)
    flight.current = null
    setFlying(false)
  }

  useEffect(() => {
    let m
    try {
      m = new Map({
        container: el.current,
        style: STYLE,
        center: [-88.95, 13.9],
        zoom: 8.4,
        pitch: 55,
        bearing: -10,
        maxPitch: 75,
      })
    } catch (e) {
      setMapError(e.message)
      return
    }
    map.current = m
    m.addControl(new NavigationControl({ visualizePitch: true }))
    m.on('load', () => {
      m.setTerrain({ source: 'dem', exaggeration: 1.6 })
      m.addSource('river', {
        type: 'geojson',
        data: { type: 'Feature', geometry: { type: 'LineString', coordinates: river.coords }, properties: {} },
      })
      m.addLayer({ id: 'river-halo', type: 'line', source: 'river', paint: { 'line-color': '#ffffff', 'line-width': 7, 'line-opacity': 0.6 } })
      m.addLayer({ id: 'river', type: 'line', source: 'river', paint: { 'line-color': '#1f7ae0', 'line-width': 4 } })
      const bounds = river.coords.reduce((b, c) => b.extend(c), new LngLatBounds(river.coords[0], river.coords[0]))
      m.fitBounds(bounds, { padding: 50, pitch: 50, duration: 0 })
    })
    for (const st of stations) {
      const node = document.createElement('button')
      node.className = 'marker'
      node.textContent = st.name
      node.onclick = () => {
        stopFlight()
        setStation(st.key)
        m.flyTo({ center: [st.lon, st.lat], zoom: 12.8, pitch: 68, duration: 2500 })
      }
      markers.current[st.key] = new Marker({ element: node, anchor: 'bottom' }).setLngLat([st.lon, st.lat]).addTo(m)
    }
    return () => {
      cancelAnimationFrame(flight.current)
      m.remove()
    }
  }, [])

  useEffect(() => {
    for (const [key, marker] of Object.entries(markers.current)) marker.getElement().classList.toggle('on', key === station)
  }, [station])

  const visit = (key) => {
    stopFlight()
    setStation(key)
    const st = stations.find((x) => x.key === key)
    map.current?.flyTo({ center: [st.lon, st.lat], zoom: 12.8, pitch: 68, duration: 2500 })
  }

  const flyDownRiver = () => {
    if (flying) return stopFlight()
    const m = map.current
    const c = river.coords
    const seconds = 60
    const ahead = 25
    let start = null
    let bearing = null
    setFlying(true)
    const step = (t) => {
      start ??= t
      const f = Math.min((t - start) / (seconds * 1000), 1)
      const x = f * (c.length - 1)
      const i = Math.floor(x)
      const a = c[i]
      const b = c[Math.min(i + 1, c.length - 1)]
      const center = [a[0] + (b[0] - a[0]) * (x - i), a[1] + (b[1] - a[1]) * (x - i)]
      const target = c[Math.min(i + ahead, c.length - 1)]
      const heading = (Math.atan2((target[0] - center[0]) * Math.cos((center[1] * Math.PI) / 180), target[1] - center[1]) * 180) / Math.PI
      // turn smoothly instead of snapping to every meander
      bearing = bearing == null ? heading : bearing + (((heading - bearing + 540) % 360) - 180) * 0.02
      m.jumpTo({ center, bearing, zoom: 12, pitch: 65 })
      if (f < 1) flight.current = requestAnimationFrame(step)
      else stopFlight()
    }
    flight.current = requestAnimationFrame(step)
  }

  return (
    <div className="river-layout">
      <div className="map-box">
        {mapError ? <p className="card">The 3D map needs WebGL, which is not available here: {mapError}</p> : <div ref={el} className="map" />}
        {!mapError && (
          <button className="fly" onClick={flyDownRiver}>
            {flying ? '■ Stop' : '▶ Fly from source to sea'}
          </button>
        )}
      </div>
      <aside className="card">
        <label className="field">
          <span>Location</span>
          <select value={station} onChange={(e) => visit(e.target.value)}>
            {stations.map((x) => (
              <option key={x.key} value={x.key}>
                km {Math.round(x.km)} · {x.name}
              </option>
            ))}
          </select>
        </label>
        <p className="sub">
          {s.desc}. Elevation about {fmt(s.elevation)} m.
        </p>
        <Segmented label="Flow scenario" options={SCENARIOS} value={scenario} onChange={setScenario} />
        <div className="big">
          {fmt(q)} <small>m³/s</small>
        </div>
        <div className="muted">
          {scenario === 'latest' ? `Simulated on ${s.lastDate}` : scenario === 'max' ? `Simulated on ${s.maxDate}` : 'From 1940–2026 simulations'}
        </div>
        <CrossSection depth={depth} maxDepth={maxDepth} width={s.width} />
        <label className="field">
          <span>Channel roughness (Manning n): {roughness.toFixed(3)}</span>
          <input type="range" min="0.025" max="0.07" step="0.005" value={roughness} onChange={(e) => setRoughness(+e.target.value)} />
        </label>
        <p className="warning">
          ⚠ Depth is a rough physical estimate from flow, an assumed width and a terrain-derived slope. It is not measured and ignores
          dams and reservoirs. Do not use it for safety decisions.
        </p>
        <button className="primary" onClick={() => go('forecast')}>See forecasts here</button>
      </aside>
    </div>
  )
}
