import { Card } from './common.jsx'

export default function Method({ stations }) {
  return (
    <>
      <Card title="Data">
        <ul>
          <li>
            <strong>River flow:</strong> GEOGloWS v2 daily retrospective simulation, 1940–2026, for {stations.length} reaches of the main channel
            (IDs {stations.map((s) => s.riverId).join(', ')}).
          </li>
          <li>
            <strong>Rain:</strong> ERA5 daily precipitation at 11 points across the basin, from the Open-Meteo archive.
          </li>
          <li>
            <strong>3D view:</strong> river path © OpenStreetMap contributors (ODbL); elevation from the Mapzen terrain tiles on AWS Open Data.
          </li>
        </ul>
      </Card>
      <Card title="How the 3D simulator works">
        <ul>
          <li>The terrain is a 300 × 300 elevation grid of the basin, with heights exaggerated four times, drawn directly with WebGL.</li>
          <li>River width and colour follow the daily flow at the 7 locations, interpolated along the channel.</li>
          <li>Rain falls around the 11 ERA5 points, denser where more rain was recorded that day.</li>
          <li>The channel model converts flow into depth with Manning’s equation. Its banks are set at the flood threshold.</li>
        </ul>
      </Card>
      <Card title="How the forecast works">
        <ol>
          <li>For each location and each horizon (1 to 7 days) a model predicts how much the logarithm of the flow will change.</li>
          <li>Inputs: recent flow, rain accumulated over 1–30 days, time of year and, in the extended model, the flow at every location upstream.</li>
          <li>Training uses 1940–2010. The uncertainty range is calibrated on 2011–2015. All scores come from 2016–2026, which the model never saw.</li>
          <li>It is compared with two baselines: persistence (nothing changes) and linear regression.</li>
        </ol>
      </Card>
      <Card title="Limits: please read">
        <ul>
          <li>
            <strong>The “observed” flow is itself a simulation.</strong> There are no river gauge measurements in this project, so the scores show how
            well we predict GEOGloWS, not the real river.
          </li>
          <li>
            <strong>Upstream skill is probably optimistic.</strong> GEOGloWS moves water from upstream to downstream by a fixed routing rule, which
            a model can learn more easily than a real river.
          </li>
          <li>
            <strong>Dams are ignored.</strong> The Lempa has large hydroelectric reservoirs whose releases change the real flow.
          </li>
          <li>
            <strong>Depth is an estimate</strong> from Manning’s equation with assumed channel width and roughness. It has not been validated.
          </li>
          <li>
            <strong>Not a warning system.</strong> For flood alerts in El Salvador, follow the official authorities.
          </li>
        </ul>
      </Card>
      <Card title="Next steps">
        <ul>
          <li>Validate against gauge records from the Salvadoran environment ministry (MARN) or the hydropower commission (CEL).</li>
          <li>Add rain forecasts as an input, the most promising way to improve 3–7 day skill.</li>
          <li>Include reservoir release data, and survey real channel cross-sections to turn flow into reliable depth.</li>
        </ul>
      </Card>
    </>
  )
}
