import { lazy, Suspense, useEffect, useState } from 'react'
import { useJson } from './common.jsx'
import Overview from './views/Overview.jsx'
import Forecast from './views/Forecast.jsx'
import Results from './views/Results.jsx'
import History from './views/History.jsx'
import Method from './views/Method.jsx'

const River3D = lazy(() => import('./views/River3D.jsx'))

const TABS = [
  ['overview', 'Overview'],
  ['river', '3D river'],
  ['forecast', 'Forecasts'],
  ['results', 'Results analysis'],
  ['history', '86-year history'],
  ['method', 'Method & limits'],
]

const tabFromHash = () => {
  const h = window.location.hash.slice(1)
  return TABS.some(([k]) => k === h) ? h : 'overview'
}

export default function App() {
  const [tab, setTab] = useState(tabFromHash)
  const [station, setStation] = useState('bajolempa')
  const stations = useJson('stations.json')
  const results = useJson('results.json')
  const river = useJson('river.json')
  const study = useJson('study.json')

  useEffect(() => {
    const onHash = () => setTab(tabFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const go = (key) => {
    window.location.hash = key
    window.scrollTo(0, 0)
  }

  const error = [stations, results, river, study].find((s) => s.error)?.error
  const ready = stations.data && results.data && river.data && study.data
  const props = ready && {
    stations: stations.data,
    results: results.data,
    river: river.data,
    study: study.data,
    station,
    setStation,
    go,
  }

  return (
    <>
      <header>
        <div className="brand">
          <strong>Lempa River Forecast</strong>
          <span>El Salvador · machine learning for river flow</span>
        </div>
        <nav>
          {TABS.map(([key, label]) => (
            <a key={key} href={`#${key}`} className={tab === key ? 'on' : ''} aria-current={tab === key ? 'page' : undefined}>
              {label}
            </a>
          ))}
        </nav>
      </header>
      <main>
        {error && <p className="card">Could not load data: {error}</p>}
        {!error && !ready && <p className="loading">Loading data…</p>}
        {ready && (
          <Suspense fallback={<p className="loading">Loading 3D map…</p>}>
            {tab === 'overview' && <Overview {...props} />}
            {tab === 'river' && <River3D {...props} />}
            {tab === 'forecast' && <Forecast {...props} />}
            {tab === 'results' && <Results {...props} />}
            {tab === 'history' && <History {...props} />}
            {tab === 'method' && <Method {...props} />}
          </Suspense>
        )}
      </main>
    </>
  )
}
