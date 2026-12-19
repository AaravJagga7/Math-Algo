import { useMemo, useState } from 'react'
import { evaluate } from './math.js'
import { data } from './data.js'
import { BEST, X1, lossAt } from './glucose.js'
import { useSize, useSteps, useTween } from './hooks.js'
import { Legend, Slider, Stat, fmt } from './ui.jsx'

// The start stays below 2.5: beyond that a plain Newton jump overshoots, and the
// full solver in math.js would shorten the step.
// One weight moves (the glucose weight); the intercept stays at its best value.
const A = BEST.b[0], L = data.n / 4 // curvature that is never exceeded: sum(z²)/4 = 768/4
const at = (b) => { const e = evaluate(X1, data.y, [A, b]); return { b, f: e.loss, g: e.g[1], h: e.H[1][1] } }
const XR = [-1.4, 3.4], YR = [385, 820]

export default function Jump() {
  const [start, setStart] = useState(-0.8)
  const [kind, setKind] = useState('newton')
  const nw = kind === 'newton'
  const path = useMemo(() => {
    const p = [at(start)]
    while (Math.abs(p.at(-1).g) > 1e-3 && p.length < 60) { const e = p.at(-1); p.push(at(e.b - e.g / (nw ? e.h : L))) }
    return p
  }, [start, kind])
  const s = useSteps(path.length - 1, 1300)
  const e = path[s.k], curve = nw ? e.h : L, next = e.b - e.g / curve
  const [ball, pb, pf, pg, ph] = useTween([e.b, e.b, e.f, e.g, curve], 700)
  const [ref, { w }] = useSize()
  const H = 360, l = 46, r = 12, t = 12, bt = 42
  const px = (b) => l + ((b - XR[0]) / (XR[1] - XR[0])) * (w - l - r)
  const py = (f) => t + ((YR[1] - f) / (YR[1] - YR[0])) * (H - t - bt)
  const plot = (f) => Array.from({ length: 121 }, (_, i) => { const b = XR[0] + ((XR[1] - XR[0]) * i) / 120; return `${i ? 'L' : 'M'}${px(b).toFixed(1)},${py(f(b)).toFixed(1)}` }).join('')
  const guess = (b) => pf + pg * (b - pb) + (ph / 2) * (b - pb) ** 2
  const low = guess(pb - pg / ph)
  const color = nw ? 'var(--newton)' : 'var(--gd)'
  return (
    <section id="jump">
      <h2>How one jump works</h2>
      <p>Both methods replace the true error curve by a parabola and jump to its lowest point. Newton bends the parabola to match the real curve. Gradient descent always uses the same narrow one, so its jumps are short.</p>
      <div className="split">
        <figure className="chart">
          <figcaption>Error as the glucose weight changes</figcaption>
          <Legend items={[{ name: 'True error', color: '#fff' }, { name: 'Parabola', color }]} />
          <div ref={ref}><svg width={w} height={H} role="img" aria-label="True error curve with the parabola used for the next jump">
            <defs><clipPath id="plot"><rect x={l} y={t} width={Math.max(0, w - l - r)} height={H - t - bt} /></clipPath></defs>
            {[400, 500, 600, 700, 800].map((v) => <g key={v}><line x1={l} x2={w - r} y1={py(v)} y2={py(v)} className="grid" /><text x={l - 8} y={py(v) + 4} textAnchor="end">{v}</text></g>)}
            {[-1, 0, 1, 2, 3].map((v) => <text key={v} x={px(v)} y={H - bt + 18} textAnchor="middle">{v < 0 ? `−${-v}` : v}</text>)}
            <text x={(l + w - r) / 2} y={H - 6} textAnchor="middle">glucose weight</text>
            {w > 0 && <g clipPath="url(#plot)">
              <path d={plot((b) => lossAt(A, b))} fill="none" stroke="#fff" />
              <path d={plot(guess)} fill="none" stroke={color} strokeDasharray="7 6" />
              <line x1={px(pb - pg / ph)} x2={px(pb - pg / ph)} y1={py(low)} y2={py(lossAt(A, pb - pg / ph))} stroke={color} strokeWidth="1.5" />
              <circle cx={px(pb - pg / ph)} cy={py(low)} r="5" fill="var(--surface)" stroke={color} strokeWidth="2" />
              <circle cx={px(ball)} cy={py(lossAt(A, ball))} r="9" fill={color} stroke="var(--surface)" strokeWidth="2.5" />
            </g>}
          </svg></div>
          <p className="readout">The open circle is the lowest point of the parabola. The next jump lands directly above or below it, on the true curve.</p>
        </figure>
        <div className="panel">
          <div className="row" role="group" aria-label="Method">
            <button aria-pressed={nw} onClick={() => { setKind('newton'); s.set(0) }}>Newton</button>
            <button aria-pressed={!nw} onClick={() => { setKind('gd'); s.set(0) }}>Gradient descent</button>
          </div>
          <Slider label="Starting weight" value={start} shown={fmt(start, 1)} min={-1} max={2.4} step={0.1} onChange={(v) => { setStart(v); s.set(0) }} />
          <div className="row">
            <button className="primary" onClick={s.toggle}>{s.playing ? 'Pause' : 'Play'}</button>
            <button onClick={() => s.set(s.k + 1)} disabled={s.k >= path.length - 1}>Next jump</button>
            <button onClick={() => s.set(0)} disabled={s.k === 0}>Reset</button>
          </div>
          <dl className="stats">
            <Stat label="Jump">{s.k} of {path.length - 1}</Stat>
            <Stat label="Error">{e.f.toFixed(3)}</Stat>
            <Stat label="Slope g">{fmt(e.g, 2)}</Stat>
            <Stat label={nw ? 'Curvature h (measured)' : 'Curvature L (fixed)'}>{curve.toFixed(1)}</Stat>
          </dl>
          <p className="note">Next weight = {fmt(e.b, 3)} − ({fmt(e.g, 2)} ÷ {curve.toFixed(1)}) = {fmt(next, 3)}</p>
        </div>
      </div>
    </section>
  )
}
