import { useEffect, useRef } from 'react'
import { createBasin } from './terrain3d.js'
import sim from './events.json'
import prob from './prob.json'

/** Slowly rotating basin behind the title of the overview page. */
export default function HeroTerrain({ stations, river }) {
  const canvas = useRef(null)
  useEffect(() => {
    const basin = createBasin(canvas.current, { river, stations, rainPoints: sim.rainPoints })
    if (!basin) return
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const state = { q: stations.map((s) => s.mean), rain: sim.rainPoints.map(() => 0), p75: stations.map((s) => prob[s.key].p75), selected: null }
    let frame
    const loop = (ms) => {
      const time = still ? 0 : ms / 1000
      const wide = canvas.current.clientWidth > 700
      basin.draw({ target: [wide ? -45 : 0, 0, 10], yaw: Math.sin(time * 0.07) * 0.55 - 0.1, pitch: 0.62, dist: wide ? 215 : 330 }, time, state)
      frame = requestAnimationFrame(loop)
    }
    frame = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(frame)
  }, [])
  return <canvas ref={canvas} aria-hidden="true" />
}
