// The glucose-only model. It has two weights, so its real loss can be drawn.
import { design, evaluate, newton, norm } from './math.js'
import { data } from './data.js'

export const X1 = design(data, [1])
export const BEST = newton(X1, data.y, { rtol: 1e-12 }).at(-1)
export const STOP = 1e-6 * norm(evaluate(X1, data.y, [0, 0]).g)

// Patients with equal glucose share a curve: [z, number with diabetes, number without]
const GROUPS = [...data.raw.reduce((m, r, i) => {
  const g = m.get(r[1]) ?? [X1[i][1], 0, 0]
  g[data.y[i] ? 1 : 2]++
  return m.set(r[1], g)
}, new Map()).values()]

/** Same value as loss(X1, y, [a, b]), but fast enough to draw with. */
export function lossAt(a, b) {
  let s = 0
  for (const [z, yes, no] of GROUPS) {
    const t = a + b * z, l = Math.log1p(Math.exp(-Math.abs(t)))
    s += t > 0 ? yes * l + no * (t + l) : yes * (l - t) + no * l
  }
  return s
}
