import { useState } from 'react'
import { FEATURES, sigmoid } from './math.js'
import { data, FULL } from './data.js'
import { Slider, fmt, M } from './ui.jsx'
import { useServer } from './api.js'

const RANGE = FEATURES.map((_, j) => {
  const c = data.raw.map((r) => r[j])
  return [Math.min(...c), Math.max(...c)]
})

/** Eight petals, one per measurement. Size = how hard it pushes, colour = direction. */
function Flower({ parts, p }) {
  const big = Math.max(1, ...parts.map(Math.abs))
  const petals = parts.map((v, j) => {
    const a = ((j - 2) * Math.PI) / 4, r = 29 + (15 * Math.abs(v)) / big, d = 32 + r
    return { r, x: 180 + d * Math.cos(a), y: 160 + d * Math.sin(a), lx: 180 + (j % 4 === 2 ? 126 : 150) * Math.cos(a), ly: 165 + 140 * Math.sin(a), up: v >= 0, cos: Math.cos(a) }
  })
  return (
    <svg className="flower" viewBox="0 0 360 320" role="img" aria-label={`${(100 * p).toFixed(1)}% estimated probability. The petals show how each measurement pushes the score.`}>
      <g className="outline">{petals.map((q, j) => <circle key={j} cx={q.x} cy={q.y} r={q.r} />)}<circle cx="180" cy="160" r="62" /></g>
      {petals.map((q, j) => <circle key={j} cx={q.x} cy={q.y} r={q.r} className={q.up ? 'up-fill' : 'down-fill'} />)}
      <circle cx="180" cy="160" r="50" className="core" />
      <text x="180" y="169" textAnchor="middle" className="pct">{(100 * p).toFixed(0)}%</text>
      {petals.map((q, j) => <text key={j} x={q.lx} y={q.ly} textAnchor={Math.abs(q.cos) < 0.1 ? 'middle' : q.cos > 0 ? 'start' : 'end'}>{['Pregnancies', 'Glucose', 'Pressure', 'Skin', 'Insulin', 'BMI', 'Pedigree', 'Age'][j]}</text>)}
    </svg>
  )
}

export default function Predict() {
  const [id, setId] = useState(1)
  const [x, setX] = useState(data.raw[0])
  const edited = x.some((v, j) => v !== data.raw[id - 1][j])
  const { info, result } = useServer(x)
  const parts = result ? result.parts : x.map((v, j) => (FULL.b[j + 1] * (v - data.mean[j])) / data.sd[j])
  const intercept = result ? result.intercept : FULL.b[0]
  const eta = intercept + parts.reduce((a, b) => a + b, 0)
  const p = sigmoid(eta)
  const load = (k) => { const i = Math.min(data.n, Math.max(1, Math.round(k) || 1)); setId(i); setX(data.raw[i - 1]) }
  const big = Math.max(1, ...parts.map(Math.abs))
  return (
    <section id="predict">
      <h2>Try the trained model</h2>
      <p>Pick a real patient, then change a measurement and watch the probability move. {result ? `Predictions come from the Python backend, whose model was trained on ${info.data.train} patients.` : 'The model was trained in your browser when this page loaded.'}</p>
      <div className="split">
        <div className="panel">
          <div className="row">
            <label className="num">Patient <input type="number" min="1" max={data.n} value={id} onChange={(e) => load(+e.target.value)} /> of {data.n}</label>
            <button onClick={() => load(id - 1)} disabled={id === 1}>Previous</button>
            <button onClick={() => load(id + 1)} disabled={id === data.n}>Next</button>
            <button onClick={() => load(id)} disabled={!edited}>Reset values</button>
          </div>
          {FEATURES.map((f, j) => (
            <Slider key={f.name} label={f.name} value={x[j]} shown={`${x[j]}${f.unit ? ' ' + f.unit : ''}`}
              min={RANGE[j][0]} max={RANGE[j][1]} step={f.step} onChange={(v) => setX(x.map((o, i) => (i === j ? v : o)))} />
          ))}
          <p className="note">A classroom model, not medical advice. A value of 0 for glucose, blood pressure, skin thickness, insulin or BMI means "not measured" in this dataset.{result && ' The backend fills it with the middle value of the training patients.'}</p>
        </div>
        <div className="panel">
          <Flower parts={parts} p={p} />
          <p className="hero"><strong>{(100 * p).toFixed(1)}%</strong> estimated probability of diabetes</p>
          <p>{edited ? `You have changed patient ${id}, so there is no recorded outcome to compare with.` : `Recorded outcome for patient ${id}: ${data.y[id - 1] ? 'diabetes' : 'no diabetes'}.`}</p>
          {result && <p>{result.flagged ? 'Flagged for follow-up' : 'Not flagged'}: the cut-off is {(100 * result.threshold).toFixed(1)}%. On {info.data.test} test patients kept out of training, it caught {info.test.at_threshold.tp} of the {info.data.test_positive} with diabetes and wrongly flagged {info.test.at_threshold.fp} of the {info.data.test - info.data.test_positive} without.</p>}
          <h3>What pushed the score</h3>
          <ul className="bars">
            {parts.map((v, j) => (
              <li key={j}><span>{FEATURES[j].name}</span>
                <span className="track"><i className={v >= 0 ? 'up' : 'down'} style={{ width: `${(48 * Math.abs(v)) / big}%` }} /></span>
                <b>{v >= 0 ? '+' : '−'}{Math.abs(v).toFixed(2)}</b></li>
            ))}
          </ul>
          <p className="note">Orange raises the risk, blue lowers it. Bigger petals push harder. Adding the intercept {fmt(intercept, 2)} gives <M>{`\\eta=${eta.toFixed(2)}`}</M>, and <M>{`p=1/(1+e^{-\\eta})=${p.toFixed(3)}`}</M>.</p>
        </div>
      </div>
    </section>
  )
}
