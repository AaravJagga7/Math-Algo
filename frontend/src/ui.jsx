import { useMemo, useRef, useState, useEffect } from 'react'
import katex from 'katex'

export function M({ children, block }) {
  const html = useMemo(() => katex.renderToString(children, { displayMode: !!block, throwOnError: false }), [children, block])
  return block ? <div className="eq" dangerouslySetInnerHTML={{ __html: html }} /> : <span dangerouslySetInnerHTML={{ __html: html }} />
}

export const fmt = (v, d = 3) => {
  if (v === 0) return '0'
  const a = Math.abs(v)
  if (a < 10 ** -d || a >= 1e6) {
    const [m, e] = v.toExponential(1).split('e')
    return `${m.replace('-', '−')} × 10${[...String(+e)].map((c) => (c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[c])).join('')}`
  }
  return v.toFixed(d).replace('-', '−')
}

export function Slider({ label, value, shown, min, max, step = 1, onChange }) {
  return (
    <label className="slider">
      <span>{label}</span>
      <output>{shown ?? value}</output>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} />
    </label>
  )
}

export function Stat({ label, children }) {
  return <div className="stat"><dt>{label}</dt><dd>{children}</dd></div>
}

/** Width of the container, so SVG text keeps its size on small screens. */
export function useWidth() {
  const ref = useRef(null)
  const [w, setW] = useState(600)
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(260, e.contentRect.width)))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return [ref, w]
}

const sup = (e) => [...String(e)].map((c) => (c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[c])).join('')

/** Line chart with log y, optional log(1+x) x axis, legend and hover read-out.
 *  series: [{ name, color, values }] where index = iteration. */
export function LineChart({ title, series, logX, mark, xLabel = 'iteration', floor = 1e-12 }) {
  const [ref, W] = useWidth()
  const [hover, setHover] = useState(null)
  const H = 300, L = 48, R = 14, T = 12, B = 42
  const xMax = Math.max(1, ...series.map((s) => s.values.length - 1))
  const all = series.flatMap((s) => s.values).map((v) => Math.max(v, floor))
  const lo = Math.floor(Math.log10(all.reduce((a, b) => Math.min(a, b)))), hi = Math.max(lo + 1, Math.ceil(Math.log10(all.reduce((a, b) => Math.max(a, b)))))
  const fx = (k) => (logX ? Math.log1p(k) / Math.log1p(xMax) : k / xMax)
  const px = (k) => L + fx(k) * (W - L - R)
  const py = (v) => T + ((hi - Math.log10(Math.max(v, floor))) / (hi - lo)) * (H - T - B)
  const every = Math.ceil((hi - lo) / 6)
  const yt = []; for (let e = hi; e >= lo; e -= every) yt.push(e)
  const xt = logX
    ? [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000].filter((k) => k <= xMax)
    : [...new Set([0, 1, 2, 3, 4, 5].map((i) => Math.round((i * xMax) / 5)))]
  const move = (e) => {
    const f = Math.min(1, Math.max(0, (e.clientX - e.currentTarget.getBoundingClientRect().left - L) / (W - L - R)))
    setHover(Math.round(logX ? Math.expm1(f * Math.log1p(xMax)) : f * xMax))
  }
  const at = hover === null ? null : Math.min(hover, xMax)
  return (
    <figure ref={ref} className="chart">
      <figcaption>{title}</figcaption>
      {series.length > 1 && <Legend items={series} />}
      <svg width={W} height={H} role="img" aria-label={title} onPointerMove={move} onPointerLeave={() => setHover(null)}>
        {yt.map((e) => <g key={e}><line x1={L} x2={W - R} y1={py(10 ** e)} y2={py(10 ** e)} className="grid" /><text x={L - 8} y={py(10 ** e) + 4} textAnchor="end">10{sup(e)}</text></g>)}
        {xt.map((k) => <text key={k} x={px(k)} y={H - B + 18} textAnchor="middle">{k.toLocaleString('en')}</text>)}
        <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle">{xLabel}</text>
        {mark != null && <line x1={px(mark)} x2={px(mark)} y1={T} y2={H - B} className="now" />}
        {at !== null && <line x1={px(at)} x2={px(at)} y1={T} y2={H - B} className="cross" />}
        {series.map((s) => <g key={s.name}>
          <path d={s.values.map((v, k) => `${k ? 'L' : 'M'}${px(k).toFixed(1)},${py(v).toFixed(1)}`).join('')} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" />
          {s.values.length <= 45 && s.values.map((v, k) => <circle key={k} cx={px(k)} cy={py(v)} r="4" fill={s.color} stroke="var(--surface)" strokeWidth="1.5" />)}
        </g>)}
      </svg>
      <p className="readout">
        {at === null ? 'Point at the chart to read values.' : <>Iteration {at.toLocaleString('en')}: {series.map((s) => `${s.name} ${at < s.values.length ? fmt(s.values[at]) : 'finished'}`).join(', ')}</>}
      </p>
    </figure>
  )
}

export function Legend({ items }) {
  return <ul className="legend">{items.map((s) => <li key={s.name}><i style={{ background: s.color }} />{s.name}</li>)}</ul>
}
