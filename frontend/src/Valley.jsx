import { useEffect, useMemo, useRef, useState } from 'react'
import { gradientDescent, newton } from './math.js'
import { data } from './data.js'
import { BEST, STOP, X1, lossAt } from './glucose.js'
import { ease, reducedMotion, useSize } from './hooks.js'

const STARTS = [[0.9, 2], [-1.2, -0.5], [0.7, -0.4], [0.9, 0.2]]
const TOP = 430 // the bowl is cut off this far above the lowest loss
const HEIGHT = 2.1, RINGS = 18, SPOKES = 72, STEP_MS = 620
const lift = (a, b) => ((lossAt(a, b) - BEST.loss) / TOP) * HEIGHT

// Each ring joins points of equal loss. The loss is convex, so along every
// direction from the bottom it rises steadily and bisection finds the crossing.
const BOWL = Array.from({ length: RINGS }, (_, i) => {
  const level = ((i + 1) / RINGS) ** 2
  return Array.from({ length: SPOKES }, (_, j) => {
    const t = (2 * Math.PI * j) / SPOKES, c = Math.cos(t), s = Math.sin(t)
    let lo = 0, hi = 9
    for (let n = 0; n < 20; n++) {
      const r = (lo + hi) / 2
      if (lossAt(BEST.b[0] + r * c, BEST.b[1] + r * s) - BEST.loss < level * TOP) lo = r
      else hi = r
    }
    return [BEST.b[0] + lo * c, BEST.b[1] + lo * s, level * HEIGHT]
  })
})
const TILT = 0.72
const MID = [0, 1].map((k) => BOWL.at(-1).reduce((s, p) => s + p[k], 0) / SPOKES)

/** Flat position (and depth) of a 3D point, seen from angle yaw. */
const project = ([a, b, z], yaw) => {
  const x = a - MID[0], y = b - MID[1], c = Math.cos(yaw), s = Math.sin(yaw), depth = y * c - x * s
  return [x * c + y * s, -depth * Math.sin(TILT) - z * Math.cos(TILT), depth]
}
const box = (yaw) => {
  const p = BOWL.flat().map((q) => project(q, yaw)), xs = p.map((q) => q[0]), ys = p.map((q) => q[1])
  return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
}
// Largest size over a full turn, so the bowl always fits and never changes scale.
const FIT = Array.from({ length: 24 }, (_, i) => box((i * Math.PI) / 12)).reduce(([w, h], b) => [Math.max(w, b[1] - b[0]), Math.max(h, b[3] - b[2])], [0, 0])

/** Points on the surface under the straight line between two steps. */
const onSurface = (p, q, upTo = 1) => Array.from({ length: 19 }, (_, i) => {
  const u = (i / 18) * upTo, a = p[0] + (q[0] - p[0]) * u, b = p[1] + (q[1] - p[1]) * u
  return [a, b, lift(a, b)]
})

export default function Valley() {
  const [ref, { w, h }] = useSize()
  const canvas = useRef(null)
  const [run, setRun] = useState({ start: 0, id: 0 })
  const [k, setK] = useState(0)
  const view = useRef({ yaw: -0.5, t: 0 })
  const paths = useMemo(() => {
    const opt = { b0: STARTS[run.start], stopAt: STOP }
    return [
      { name: 'Gradient descent', color: '#ff8a4c', b: gradientDescent(X1, data.y, opt).path },
      { name: 'Newton', color: '#6ea8ff', b: newton(X1, data.y, opt).map((e) => e.b) },
    ].map((p) => ({ ...p, seg: p.b.slice(1).map((q, i) => onSurface(p.b[i], q)) }))
  }, [run])
  const last = Math.max(...paths.map((p) => p.b.length)) - 1

  const draw = useRef(() => {})
  draw.current = () => {
    if (!w || !h) return
    const R = Math.min(2, devicePixelRatio || 1), cv = canvas.current, g = cv.getContext('2d')
    if (cv.width !== Math.round(w * R) || cv.height !== Math.round(h * R)) { cv.width = Math.round(w * R); cv.height = Math.round(h * R) }
    g.setTransform(R, 0, 0, R, 0, 0)
    g.clearRect(0, 0, w, h)
    const { yaw, t } = view.current, [x0, x1, y0, y1] = box(yaw)
    const scale = Math.min((w - 24) / FIT[0], (h - 24) / FIT[1])
    const at = (p) => {
      const [x, y, depth] = project(p, yaw)
      return [w / 2 + scale * (x - (x0 + x1) / 2), h / 2 + scale * (y - (y0 + y1) / 2), depth]
    }
    const line = (pts, color, width, alpha) => {
      g.beginPath()
      pts.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])))
      g.strokeStyle = color; g.lineWidth = width; g.globalAlpha = alpha; g.lineJoin = g.lineCap = 'round'; g.stroke()
    }
    const rings = BOWL.map((ring) => ring.map(at))
    // Far side brighter than the near side, so the inside of the bowl reads clearly.
    const fade = (d) => 0.16 + 0.34 * Math.min(1, Math.max(0, (d + 2.5) / 5))
    rings.forEach((ring, i) => ring.forEach((p, j) => line([p, ring[(j + 1) % SPOKES]], '#fff', i === RINGS - 1 ? 1.6 : 1, fade(p[2]) * (i === RINGS - 1 ? 1.5 : 1))))
    for (let j = 0; j < SPOKES; j += 3) for (let i = 0; i < RINGS - 1; i++) line([rings[i][j], rings[i + 1][j]], '#fff', 1, fade(rings[i][j][2]) * 0.6)
    for (const p of paths) {
      const n = Math.min(Math.floor(t), p.b.length - 1), u = n < p.b.length - 1 ? ease(t - n) : 0
      const dot = (b, r) => { const q = at([...b, lift(...b)]); g.globalAlpha = 1; g.fillStyle = p.color; g.beginPath(); g.arc(q[0], q[1], r, 0, 7); g.fill() }
      for (let i = 0; i < n; i++) line(p.seg[i].map(at), p.color, 3, 1)
      if (u > 0) line(onSurface(p.b[n], p.b[n + 1], u).map(at), p.color, 3, 1)
      p.b.slice(0, n + 1).forEach((b) => dot(b, 3.5))
      const now = u > 0 ? p.b[n].map((v, c) => v + (p.b[n + 1][c] - v) * u) : p.b[n]
      dot(now, 9); g.strokeStyle = '#141414'; g.lineWidth = 2.5; g.stroke()
    }
    g.globalAlpha = 1
  }

  useEffect(() => { draw.current() }, [w, h, run])
  useEffect(() => {
    view.current.t = 0; setK(0)
    if (reducedMotion()) { view.current.t = last; setK(last); draw.current(); return }
    let id, prev
    const tick = (now) => {
      // Cap the time step so the race waits while the browser tab is hidden.
      view.current.t = Math.min(last, view.current.t + (prev ? Math.min(50, now - prev) : 0) / STEP_MS); prev = now
      setK(Math.floor(view.current.t)); draw.current()
      if (view.current.t < last) id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [run, last])

  const turn = (d) => { view.current.yaw += d; draw.current() }
  const drag = (e) => { if (e.buttons) turn(e.movementX * 0.008) }
  return (
    <div className="valley">
      <div className="stage" ref={ref}>
        <canvas ref={canvas} onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)} onPointerMove={drag}
          role="img" aria-label="3D bowl showing the model's error. Newton and gradient descent travel to its lowest point." />
      </div>
      <div className="race-bar">
        <dl>{[...paths].reverse().map((p) => {
          const n = p.b.length - 1
          return <div key={p.name} style={{ color: p.color }}><dt>{p.name}</dt><dd>{Math.min(k, n)}<small>{k >= n ? ' steps, done' : ' steps'}</small></dd></div>
        })}</dl>
        <p>The bowl is the real error of a glucose-only model on 768 patients. The bottom is the best model. Drag to turn it.</p>
        <div className="row">
          <button onClick={() => turn(-0.35)} aria-label="Turn left">↺</button>
          <button onClick={() => turn(0.35)} aria-label="Turn right">↻</button>
          <button onClick={() => setRun({ start: run.start, id: run.id + 1 })}>Replay</button>
          <button className="primary" onClick={() => setRun({ start: (run.start + 1) % STARTS.length, id: run.id + 1 })}>New start</button>
        </div>
      </div>
    </div>
  )
}
