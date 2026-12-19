import { useRef, useState } from 'react'
import { FEATURES, sigmoid } from './math.js'
import { data, FULL } from './data.js'
import { Slider, fmt, M } from './ui.jsx'
import { contributions, useTrained } from './api.js'

const RANGE = FEATURES.map((_, j) => {
  const c = data.raw.map((r) => r[j])
  return [Math.min(...c), Math.max(...c)]
})

const shown = (x, j) => `${x[j]}${FEATURES[j].unit ? ' ' + FEATURES[j].unit : ''}`
// Accepted input, the same as LIMITS in backend/model.py
const LIMITS = [[0, 25], [0, 600], [0, 250], [0, 120], [0, 1500], [0, 100], [0, 5], [21, 120]]
const OPTIONAL = [1, 2, 3, 4, 5] // may be left blank: not measured
const signed = (v) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`

/** Eight petals, one per measurement. Size = how hard it pushes, colour = direction.
    Dragging a petal (or its label) sideways changes its measurement. */
function Flower({ parts, p, x, onChange }) {
  const [active, setActive] = useState(null)
  const drag = useRef(null)
  const grab = (j) => ({
    onPointerEnter: () => drag.current || setActive(j),
    onPointerLeave: () => drag.current || setActive(null),
    onPointerDown: (e) => {
      e.currentTarget.setPointerCapture(e.pointerId)
      drag.current = { from: e.clientX, value: x[j] }
      setActive(j)
    },
    onPointerMove: (e) => {
      if (!drag.current) return
      const [lo, hi] = RANGE[j], { step } = FEATURES[j]
      const v = drag.current.value + ((e.clientX - drag.current.from) / 220) * (hi - lo)
      onChange(j, +(Math.round(Math.min(hi, Math.max(lo, v)) / step) * step).toFixed(3))
    },
    onPointerUp: () => { drag.current = null },
    onPointerCancel: () => { drag.current = null; setActive(null) },
  })
  const big = Math.max(1, ...parts.map(Math.abs))
  const petals = parts.map((v, j) => {
    const a = ((j - 2) * Math.PI) / 4, r = 29 + (15 * Math.abs(v)) / big, d = 32 + r
    return { r, x: 180 + d * Math.cos(a), y: 160 + d * Math.sin(a), lx: 180 + (j % 4 === 2 ? 126 : 150) * Math.cos(a), ly: 165 + 140 * Math.sin(a), up: v >= 0, cos: Math.cos(a) }
  })
  return (
    <>
    <svg className="flower" viewBox="0 0 360 320" role="img" aria-label={`${(100 * p).toFixed(1)}% estimated probability. The petals show how each measurement pushes the score.`}>
      <g className="outline">{petals.map((q, j) => <circle key={j} cx={q.x} cy={q.y} r={q.r} />)}<circle cx="180" cy="160" r="62" /></g>
      {petals.map((q, j) => <circle key={j} cx={q.x} cy={q.y} r={q.r} className={`petal ${q.up ? 'up-fill' : 'down-fill'}${j === active ? ' active' : ''}`} {...grab(j)} />)}
      <circle cx="180" cy="160" r="50" className="core" />
      <text x="180" y="169" textAnchor="middle" className="pct">{(100 * p).toFixed(0)}%</text>
      {petals.map((q, j) => <text key={j} className="petal" {...grab(j)} x={q.lx} y={q.ly} textAnchor={Math.abs(q.cos) < 0.1 ? 'middle' : q.cos > 0 ? 'start' : 'end'}>{['Pregnancies', 'Glucose', 'Pressure', 'Skin', 'Insulin', 'BMI', 'Pedigree', 'Age'][j]}</text>)}
    </svg>
    <p className="petal-info">{active === null ? 'Drag a bubble left or right to change its measurement.'
      : <><b>{FEATURES[active].name} {shown(x, active)}</b> {parts[active] >= 0 ? 'raises' : 'lowers'} the score ({signed(parts[active])})</>}</p>
    </>
  )
}

/** Type in your own measurements. Blank optional fields are passed on as 0, "not measured". */
function OwnForm({ form, onEdit, onAnswer }) {
  return (
    <form className="own" onSubmit={(e) => { e.preventDefault(); onAnswer(form.map(Number)) }}>
      {FEATURES.map((f, j) => (
        <label key={f.name}>
          <span>{f.name}{f.unit && ` (${f.unit})`}<small>{j === 6 ? 'family-history score, 0.08 to 2.42 in the data' : OPTIONAL.includes(j) ? 'leave blank if not measured' : j === 7 ? '21 or over' : ''}</small></span>
          <input type="number" inputMode="decimal" min={LIMITS[j][0]} max={LIMITS[j][1]} step={j === 0 ? 1 : 'any'}
            required={!OPTIONAL.includes(j)} value={form[j]} onChange={(e) => onEdit(j, e.target.value)} />
        </label>
      ))}
      <div className="row">
        <button className="primary">Get answer</button>
        <button type="button" onClick={() => onEdit(null)}>Clear</button>
      </div>
    </form>
  )
}

const EMPTY = FEATURES.map(() => '')

export default function Predict() {
  const [own, setOwn] = useState(false)       // typing own values, or looking at a real patient?
  const [form, setForm] = useState(EMPTY)
  const [answer, setAnswer] = useState(null)  // the submitted own values
  const answerPanel = useRef(null)
  const [id, setId] = useState(1)
  const [px, setPx] = useState(data.raw[0])
  const x = own ? answer ?? data.mean : px
  const edited = px.some((v, j) => v !== data.raw[id - 1][j])
  const trained = useTrained()
  const set = (j, v) => {
    const put = (old) => old.map((o, i) => (i === j ? v : o))
    if (own) { setAnswer(put); setForm((old) => old.map((o, i) => (i === j ? String(v) : o))) } else setPx(put)
  }
  const edit = (j, text) => { setAnswer(null); setForm(j === null ? EMPTY : form.map((o, i) => (i === j ? text : o))) }
  const submit = (values) => {
    setAnswer(values)
    if (answerPanel.current.getBoundingClientRect().top > innerHeight * 0.6) requestAnimationFrame(() => answerPanel.current.scrollIntoView())
  }
  const cut = trained ? trained.threshold : 0.5
  const blank = OPTIONAL.filter((j) => x[j] === 0).map((j) => FEATURES[j].name.toLowerCase())
  const parts = trained ? contributions(trained.model, x) : x.map((v, j) => (FULL.b[j + 1] * (v - data.mean[j])) / data.sd[j])
  const intercept = trained ? trained.model.coef[0] : FULL.b[0]
  const eta = intercept + parts.reduce((a, b) => a + b, 0)
  const p = sigmoid(eta)
  const load = (k) => { const i = Math.min(data.n, Math.max(1, Math.round(k) || 1)); setId(i); setPx(data.raw[i - 1]) }
  const big = Math.max(1, ...parts.map(Math.abs))
  return (
    <section id="predict">
      <h2>Try the trained model</h2>
      <p>Enter your own values, or pick a real patient and watch the probability move as you change a measurement. {trained ? `The model was trained by the Python backend on ${trained.data.train} patients.` : 'The model was trained in your browser when this page loaded.'}</p>
      <div className="split">
        <div className="panel">
          <div className="row" role="group" aria-label="Where the values come from">
            <button aria-pressed={!own} onClick={() => setOwn(false)}>Real patient</button>
            <button aria-pressed={own} onClick={() => setOwn(true)}>Enter my own values</button>
          </div>
          {own ? <OwnForm form={form} onEdit={edit} onAnswer={submit} /> : <>
          <div className="row">
            <label className="num">Patient <input type="number" min="1" max={data.n} value={id} onChange={(e) => load(+e.target.value)} /> of {data.n}</label>
            <button onClick={() => load(id - 1)} disabled={id === 1}>Previous</button>
            <button onClick={() => load(id + 1)} disabled={id === data.n}>Next</button>
            <button onClick={() => load(id)} disabled={!edited}>Reset values</button>
          </div>
          {FEATURES.map((f, j) => (
            <Slider key={f.name} label={f.name} value={x[j]} shown={shown(x, j)}
              min={RANGE[j][0]} max={RANGE[j][1]} step={f.step} onChange={(v) => set(j, v)} />
          ))}
          </>}
          <p className="note">A classroom model, not medical advice. A value of 0 for glucose, blood pressure, skin thickness, insulin or BMI means "not measured" in this dataset.{trained && ' The model fills it with the middle value of the training patients.'}</p>
        </div>
        <div className="panel" ref={answerPanel}>
          {own && !answer ? <p className="waiting">Fill in the values and press <b>Get answer</b>. The result will appear here.</p> : <>
          <Flower parts={parts} p={p} x={x} onChange={set} />
          <p className="hero"><strong>{(100 * p).toFixed(1)}%</strong> estimated probability of diabetes</p>
          {own && <p><b>{p >= cut ? 'Higher risk.' : 'Lower risk.'}</b> {blank.length > 0 && `Not measured: ${blank.join(', ')}. ${trained ? 'A middle value was used instead.' : 'These were counted as 0.'}`}</p>}
          {!own && <p>{edited ? `You have changed patient ${id}, so there is no recorded outcome to compare with.` : `Recorded outcome for patient ${id}: ${data.y[id - 1] ? 'diabetes' : 'no diabetes'}.`}</p>}
          {trained && <p>{p >= trained.threshold ? 'Flagged for follow-up' : 'Not flagged'}: the cut-off is {(100 * trained.threshold).toFixed(1)}%. On {trained.data.test} test patients kept out of training, it caught {trained.test.at_threshold.tp} of the {trained.data.test_positive} with diabetes and wrongly flagged {trained.test.at_threshold.fp} of the {trained.data.test - trained.data.test_positive} without.</p>}
          <h3>What pushed the score</h3>
          <ul className="bars">
            {parts.map((v, j) => (
              <li key={j}><span>{FEATURES[j].name}</span>
                <span className="track"><i className={v >= 0 ? 'up' : 'down'} style={{ width: `${(48 * Math.abs(v)) / big}%` }} /></span>
                <b>{signed(v)}</b></li>
            ))}
          </ul>
          <p className="note">Orange raises the risk, blue lowers it. Bigger petals push harder. Adding the intercept {fmt(intercept, 2)} gives <M>{`\\eta=${eta.toFixed(2)}`}</M>, and <M>{`p=1/(1+e^{-\\eta})=${p.toFixed(3)}`}</M>.</p>
          </>}
        </div>
      </div>
    </section>
  )
}
