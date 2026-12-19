import { useState } from 'react'
import { useSteps, useTween } from './hooks.js'
import { design, dot, newton, sigmoid } from './math.js'
import { data } from './data.js'
import { Legend, M, Slider, fmt, useWidth } from './ui.jsx'

const X = design(data, [1])
const PATH = newton(X, data.y)
const LAST = PATH.length - 1
const z = (g) => (g - data.mean[1]) / data.sd[1]

function Curve({ k, pick }) {
  const [ref, W] = useWidth()
  const H = 320, L = 44, R = 14, T = 16, B = 42
  const px = (g) => L + (g / 200) * (W - L - R), py = (p) => T + (1 - p) * (H - T - B)
  const line = (b) => Array.from({ length: 101 }, (_, i) => `${i ? 'L' : 'M'}${px(2 * i).toFixed(1)},${py(sigmoid(b[0] + b[1] * z(2 * i))).toFixed(1)}`).join('')
  const g = data.raw[pick][1]
  const b = useTween(PATH[k].b, 800)
  return (
    <figure ref={ref} className="chart">
      <figcaption>Probability of diabetes against glucose</figcaption>
      <Legend items={[{ name: `After step ${k}`, color: 'var(--newton)' }, ...(k ? [{ name: `After step ${k - 1}`, color: 'var(--faint)' }] : []), { name: 'Chosen patient', color: 'var(--gd)' }]} />
      <svg width={W} height={H} role="img" aria-label="Fitted probability curve and the 768 patients">
        {[0, 0.25, 0.5, 0.75, 1].map((p) => <g key={p}><line x1={L} x2={W - R} y1={py(p)} y2={py(p)} className="grid" /><text x={L - 8} y={py(p) + 4} textAnchor="end">{p}</text></g>)}
        {[0, 50, 100, 150, 200].map((v) => <text key={v} x={px(v)} y={H - B + 18} textAnchor="middle">{v}</text>)}
        <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle">glucose (mg/dL)</text>
        {data.raw.map((r, i) => <line key={i} x1={px(r[1])} x2={px(r[1])} y1={data.y[i] ? T : H - B} y2={data.y[i] ? T + 9 : H - B - 9} className="rug" />)}
        {k > 0 && <path d={line(PATH[k - 1].b)} fill="none" stroke="var(--faint)" strokeWidth="2" />}
        <path d={line(b)} fill="none" stroke="var(--newton)" strokeWidth="2.5" />
        <circle cx={px(g)} cy={py(sigmoid(dot(X[pick], b)))} r="6" fill="var(--gd)" stroke="var(--surface)" strokeWidth="2" />
      </svg>
      <p className="readout">Each tick is a patient: top edge has diabetes, bottom edge does not.</p>
    </figure>
  )
}

const num = (v) => {
  const s = Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(1).replace(/e([+-])(\d+)/, (_, a, b) => `\\times10^{${a === '-' ? '-' : ''}${b}}`) : v.toFixed(3)
  return s === '-0.000' ? '0.000' : s
}

export default function Steps() {
  const { k, set: setK, playing, toggle } = useSteps(LAST, 1400)
  const [pick, setPick] = useState(0)
  const e = PATH[k]
  const r = e.r[pick]
  const change = (2 * data.y[pick] - 1) * dot(X[pick], e.step)
  // Off-diagonal entries at k = 0 are zero up to rounding; show them as zero.
  const H = e.H.map((row) => row.map((v) => (Math.abs(v) < 1e-9 ? 0 : v)))
  return (
    <section id="steps">
      <h2>Newton, one step at a time</h2>
      <p>To keep the matrices small enough to check by hand, this model uses glucose only, with all 768 patients. It starts knowing nothing: every probability is one half.</p>
      <div className="split">
        <div>
          <div className="row">
            <button className="primary" onClick={toggle}>{playing ? 'Pause' : 'Play'}</button>
            <button onClick={() => setK(k - 1)} disabled={k === 0}>Back</button>
            <button onClick={() => setK(k + 1)} disabled={k === LAST}>Take a Newton step</button>
            <button onClick={() => setK(0)} disabled={k === 0}>Start again</button>
          </div>
          <Curve k={k} pick={pick} />
        </div>
        <div className="panel">
          <h3>{k === 0 ? 'At the start' : `After step ${k}`}</h3>
          <M block>{`\\beta=\\begin{pmatrix}${num(e.b[0])}\\\\${num(e.b[1])}\\end{pmatrix}\\qquad\\ell=${e.loss.toFixed(4)}`}</M>
          <M block>{`g=\\begin{pmatrix}${num(e.g[0])}\\\\${num(e.g[1])}\\end{pmatrix}`}</M>
          <M block>{`H=\\begin{pmatrix}${num(H[0][0])}&${num(H[0][1])}\\\\${num(H[1][0])}&${num(H[1][1])}\\end{pmatrix}`}</M>
          <M block>{`s=-H^{-1}g=\\begin{pmatrix}${num(e.step[0])}\\\\${num(e.step[1])}\\end{pmatrix}`}</M>
          {k === LAST && <p>The gradient is now a millionth of its starting size or less, so the method stops.</p>}
          <h3>What one patient asks for</h3>
          <Slider label="Patient" value={pick + 1} min={1} max={data.n} onChange={(v) => setPick(v - 1)} />
          <p>Glucose {data.raw[pick][1]}, {data.y[pick] ? 'has diabetes' : 'does not have diabetes'}.</p>
          <dl className="stats">
            <Cell t="Surprise r" v={fmt(r)} /><Cell t="Asks margin to rise by" v={`+${fmt(1 / (1 - r))}`} />
            <Cell t="Weight r(1−r)" v={fmt(r * (1 - r))} /><Cell t="Next step gives" v={(change > 0 ? '+' : '') + fmt(change)} />
          </dl>
          <p className="note">The patient rarely gets what they ask for, because 767 others are asking too. At the end the requests cancel out and the step is zero.</p>
        </div>
      </div>
    </section>
  )
}
const Cell = ({ t, v }) => <div className="stat"><dt>{t}</dt><dd>{v}</dd></div>
