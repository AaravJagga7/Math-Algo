import { useMemo, useState } from 'react'
import { certify, design, newton, norm } from './math.js'
import { data, ALL } from './data.js'
import { useSize, useSteps } from './hooks.js'
import { Legend, LineChart, M, Slider, Stat, fmt } from './ui.jsx'

const X = design(data, ALL)

/** One line per patient: how far the model has pushed them to the right or wrong side. */
function Runners({ m, y, started }) {
  const [ref, { w }] = useSize()
  const row = Math.max(10, Math.min(19, 340 / m.length)), H = m.length * row + 34, zero = w * 0.26
  // asinh keeps small margins readable while the large ones run away
  const x = (v) => Math.max(8, Math.min(w - 10, zero + (Math.asinh(v) / Math.asinh(700)) * (w - zero - 10)))
  return (
    <figure className="chart">
      <figcaption>Where the model puts each patient</figcaption>
      <Legend items={[{ name: 'Right side', color: 'var(--good)' }, { name: 'Wrong side', color: 'var(--bad)' }]} />
      <div ref={ref}><svg width={w} height={H} role="img" aria-label={`${started ? m.filter((v) => v <= 0).length : 'No'} patients on the wrong side`}>
        <rect x="0" y="0" width={zero} height={H - 28} className="zone" />
        {w > 0 && m.map((v, i) => <g key={i} className={`runner ${!started ? 'unsure' : v > 0 ? 'right' : 'wrong'}`}>
          <line x1={zero} x2={w} y1={(i + 0.5) * row} y2={(i + 0.5) * row} style={{ transform: `scaleX(${(x(v) - zero) / (w - zero)})`, transformOrigin: `${zero}px 0` }} />
          <circle cx="0" cy={(i + 0.5) * row} r={Math.min(6, row * 0.36)} style={{ transform: `translateX(${x(v)}px)` }}><title>{`Patient ${i + 1}, ${y[i] ? 'diabetes' : 'no diabetes'}: margin ${fmt(v, 2)}`}</title></circle>
        </g>)}
        <line x1={zero} x2={zero} y1="0" y2={H - 28} className="zero" />
        <text x={zero - 8} y={H - 8} textAnchor="end">wrong</text><text x={zero + 8} y={H - 8}>right, more certain →</text>
      </svg></div>
      <p className="readout">One line per patient. Distances are compressed so large ones fit.</p>
    </figure>
  )
}

export default function Separable() {
  const [m, setM] = useState(17)
  const [lam, setLam] = useState(0)
  const { path, cert } = useMemo(() => {
    const A = X.slice(0, m), t = data.y.slice(0, m)
    return { path: newton(A, t, { lam, rtol: lam ? 1e-10 : 1e-13, maxIter: 20 }), cert: certify(A, t) }
  }, [m, lam])
  const last = path.length - 1
  const { k, set: setK, playing, toggle } = useSteps(last, 550)
  const e = path[k]
  const sep = cert.verdict === 'separable'
  return (
    <section id="separable">
      <h2>When there is no answer</h2>
      <p>Train on only the first few patients in the file, using all eight measurements. If some weights put <em>every</em> patient on the correct side, the data is <strong>separable</strong>. Doubling those weights then always lowers the loss, so no best answer exists.</p>
      <div className="row controls">
        <Slider label="Use the first" value={m} shown={`${m} patients`} min={10} max={40} onChange={(v) => { setM(v); setK(0) }} />
        <button className="primary" onClick={toggle}>{playing ? 'Pause' : 'Play'}</button>
        <Slider label="Newton step" value={k} shown={`${k} of ${last}`} min={0} max={last} onChange={setK} />
        <label className="num">Ridge penalty λ <select value={lam} onChange={(ev) => setLam(+ev.target.value)}>{[0, 0.001, 0.01, 0.1, 1].map((v) => <option key={v} value={v}>{v === 0 ? 'none' : v}</option>)}</select></label>
      </div>
      <p className="verdict"><strong>{sep ? 'Separable.' : cert.verdict === 'overlapping' ? 'Overlapping.' : 'Undecided.'}</strong>{' '}
        {sep ? `Newton without a penalty proves it in ${cert.steps} steps: every margin is positive.` : cert.verdict === 'overlapping' ? `Newton without a penalty proves it in ${cert.steps} steps: the surprises balance, so the requests conflict.` : 'Neither proof was found.'}{' '}
        {sep && (lam ? 'The penalty still gives one finite answer.' : 'The weights grow without end.')}</p>
      <dl className="stats wide">
        <Stat label="Loss at this step">{fmt(e.loss)}</Stat>
        <Stat label="Loss ÷ previous loss">{k ? (e.loss / path[k - 1].loss).toFixed(4) : 'no previous step'}</Stat>
        <Stat label="Size of the weights ‖β‖">{fmt(norm(e.b), 2)}</Stat>
        <Stat label="Smallest margin">{fmt(Math.min(...e.m), 2)}</Stat>
      </dl>
      <div className="split even">
        <Runners m={e.m} y={data.y} started={k > 0} />
        <LineChart title={lam ? 'Loss including the penalty' : 'Loss'} mark={k} xLabel="Newton step" series={[{ name: 'Loss', color: 'var(--newton)', values: path.map((p) => p.loss) }]} />
      </div>
      <p>With 17 patients and no penalty, press Play. Once everyone is classified confidently, each patient asks for almost exactly +1, the step can grant it, and the loss is divided by <M>e</M> every time: the ratio settles at <M>{'1/e=0.3679'}</M>. Now add patient 18, who has diabetes with a glucose of only 107. The requests conflict and Newton settles at a finite answer.</p>
    </section>
  )
}
