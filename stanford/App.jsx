import { useState } from 'react'
import './styles.css'
import stations from './stations.json'
import results from './results.json'
import river from './river.json'
import study from './study.json'
import Overview from './Overview.jsx'
import Simulator from './Simulator.jsx'
import Forecast from './Forecast.jsx'
import Results from './Results.jsx'
import Probability from './Probability.jsx'
import Questions from './Questions.jsx'
import History from './History.jsx'
import Method from './Method.jsx'

const TABS = [
  ['overview', 'Overview', Overview],
  ['simulator', '3D simulator', Simulator],
  ['forecast', 'Forecasts', Forecast],
  ['results', 'Results analysis', Results],
  ['questions', 'Research questions', Questions],
  ['probability', 'Probability', Probability],
  ['history', '86-year history', History],
  ['method', 'Method & limits', Method],
]

export default function App() {
  const [tab, setTab] = useState('overview')
  const [station, setStation] = useState('bajolempa')
  const View = TABS.find(([key]) => key === tab)[2]

  return (
    <div className="app">
      <header>
        <div className="brand">
          <svg viewBox="0 0 32 32" aria-hidden="true">
            <path d="M16 2C16 2 5 15 5 21a11 11 0 0 0 22 0C27 15 16 2 16 2Z" fill="#35c4f0" />
            <path d="M9 21c3-3 5 2 8 0s4-2 6-1" stroke="#07111d" strokeWidth="2.4" fill="none" strokeLinecap="round" />
          </svg>
          <div>
            <strong>Lempa River Forecast</strong>
            <span>El Salvador · hydrological simulator</span>
          </div>
        </div>
        <nav>
          {TABS.map(([key, label]) => (
            <button key={key} className={tab === key ? 'on' : ''} aria-current={tab === key ? 'page' : undefined} onClick={() => setTab(key)}>
              {label}
            </button>
          ))}
        </nav>
      </header>
      <main>
        <View stations={stations} results={results} river={river} study={study} station={station} setStation={setStation} go={setTab} />
      </main>
      <footer>
        Data: GEOGloWS v2 · ERA5 via Open-Meteo · OpenStreetMap contributors · Mapzen terrain. Model simulations, not gauge measurements.
      </footer>
    </div>
  )
}
