// Logistic regression in plain JavaScript. Same algorithms as ../logreg.py.
// Rows of X are patients; the first column is 1 (intercept). y is 0 or 1.

export const FEATURES = [
  { name: 'Pregnancies', unit: '', step: 1 },
  { name: 'Glucose', unit: 'mg/dL', step: 1 },
  { name: 'Blood pressure', unit: 'mm Hg', step: 1 },
  { name: 'Skin thickness', unit: 'mm', step: 1 },
  { name: 'Insulin', unit: 'µU/mL', step: 1 },
  { name: 'BMI', unit: 'kg/m²', step: 0.1 },
  { name: 'Pedigree', unit: '', step: 0.001 },
  { name: 'Age', unit: 'years', step: 1 },
]

export const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0)
export const norm = (a) => Math.sqrt(dot(a, a))
const log1pexp = (t) => (t > 0 ? t + Math.log1p(Math.exp(-t)) : Math.log1p(Math.exp(t)))
export const sigmoid = (t) => Math.exp(-log1pexp(-t))

export function loadData(csv) {
  const rows = csv.trim().split(/\r?\n/).map((l) => l.split(',').map(Number))
  const raw = rows.map((r) => r.slice(0, 8))
  const y = rows.map((r) => r[8])
  const n = raw.length
  const mean = FEATURES.map((_, j) => raw.reduce((s, r) => s + r[j], 0) / n)
  const sd = FEATURES.map((_, j) => Math.sqrt(raw.reduce((s, r) => s + (r[j] - mean[j]) ** 2, 0) / n))
  return { raw, y, mean, sd, n }
}

/** Standardised design matrix using the chosen feature columns. */
export const design = ({ raw, mean, sd }, cols) =>
  raw.map((r) => [1, ...cols.map((j) => (r[j] - mean[j]) / sd[j])])

const margins = (X, y, b) => X.map((x, i) => (2 * y[i] - 1) * dot(x, b))

export const loss = (X, y, b, lam = 0) =>
  margins(X, y, b).reduce((s, m) => s + log1pexp(-m), 0) + (lam / 2) * dot(b, b)

/** Everything one Newton step needs, written with the surprise r = sigmoid(-margin). */
export function evaluate(X, y, b, lam = 0) {
  const d = b.length
  const m = margins(X, y, b)
  const r = m.map((v) => sigmoid(-v))
  const g = b.map((v) => lam * v)
  const H = b.map((_, i) => b.map((__, j) => (i === j ? lam : 0)))
  X.forEach((x, i) => {
    const s = 2 * y[i] - 1
    const w = r[i] * sigmoid(m[i])
    for (let j = 0; j < d; j++) {
      g[j] -= r[i] * s * x[j]
      for (let k = 0; k < d; k++) H[j][k] += w * x[j] * x[k]
    }
  })
  return { b, m, r, g, H, loss: loss(X, y, b, lam) }
}

/** Gaussian elimination with partial pivoting. Returns null if A is singular. */
export function solve(A, c) {
  const n = c.length
  const M = A.map((row, i) => [...row, c[i]])
  for (let i = 0; i < n; i++) {
    let p = i
    for (let j = i + 1; j < n; j++) if (Math.abs(M[j][i]) > Math.abs(M[p][i])) p = j
    if (M[p][i] === 0) return null
    ;[M[i], M[p]] = [M[p], M[i]]
    for (let j = i + 1; j < n; j++) {
      const f = M[j][i] / M[i][i]
      for (let k = i; k <= n; k++) M[j][k] -= f * M[i][k]
    }
  }
  const x = Array(n).fill(0)
  for (let i = n - 1; i >= 0; i--)
    x[i] = (M[i][n] - M[i].slice(i + 1, n).reduce((s, v, k) => s + v * x[i + 1 + k], 0)) / M[i][i]
  return x
}

/** Newton's method. Returns the state at every iteration, including the next step. */
export function newton(X, y, { lam = 0, rtol = 1e-6, maxIter = 50, b0, stopAt } = {}) {
  let b = b0 ?? Array(X[0].length).fill(0)
  const path = []
  let stop = 0
  for (let k = 0; k <= maxIter; k++) {
    const e = evaluate(X, y, b, lam)
    if (k === 0) stop = stopAt ?? rtol * norm(e.g)
    e.step = solve(e.H, e.g.map((v) => -v))
    path.push(e)
    if (norm(e.g) <= stop || !e.step) break
    let t = 1
    const slope = dot(e.g, e.step)
    const at = (u) => b.map((v, i) => v + u * e.step[i])
    while (t > 1e-10 && loss(X, y, at(t), lam) > e.loss + 1e-4 * t * slope + 1e-12 * e.loss) t /= 2
    b = at(t)
  }
  return path
}

const gram = (X) => X[0].map((_, i) => X[0].map((__, j) => X.reduce((s, x) => s + x[i] * x[j], 0)))

/** Eigenvalues of a symmetric matrix (Jacobi rotations), ascending. */
export function eigenvalues(S) {
  const A = S.map((r) => [...r])
  const n = A.length
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        off += Math.abs(A[p][q])
        if (A[p][q] === 0) continue
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q])
        const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.hypot(th, 1))
        const c = 1 / Math.hypot(t, 1)
        const s = t * c
        for (let k = 0; k < n; k++) [A[k][p], A[k][q]] = [c * A[k][p] - s * A[k][q], s * A[k][p] + c * A[k][q]]
        for (let k = 0; k < n; k++) [A[p][k], A[q][k]] = [c * A[p][k] - s * A[q][k], s * A[p][k] + c * A[q][k]]
      }
    if (off < 1e-12) break
  }
  return A.map((r, i) => r[i]).sort((a, b) => a - b)
}

/** Gradient descent with the safe step 1/L, L = lambda_max(X'X)/4 + lam. */
export function gradientDescent(X, y, { lam = 0, rtol = 1e-6, maxIter = 5000, b0, stopAt } = {}) {
  const L = eigenvalues(gram(X)).at(-1) / 4 + lam
  let b = b0 ?? Array(X[0].length).fill(0)
  const path = [b]
  let stop = 0
  for (let k = 0; k <= maxIter; k++) {
    const r = X.map((x, i) => sigmoid(dot(x, b)) - y[i])
    const g = b.map((v, j) => lam * v + X.reduce((s, x, i) => s + r[i] * x[j], 0))
    if (k === 0) stop = stopAt ?? rtol * norm(g)
    if (norm(g) <= stop || k === maxIter) break
    b = b.map((v, j) => v - g[j] / L)
    path.push(b)
  }
  return { path, L }
}

/** Newton steps until the margins or the residuals prove the verdict (REPORT.md, 6.3). */
export function certify(X, y) {
  const S = X.map((x, i) => x.map((v) => (2 * y[i] - 1) * v))
  const G = gram(S)
  const path = newton(X, y, { rtol: 1e-13, maxIter: 40 })
  for (let k = 0; k < path.length; k++) {
    if (Math.min(...path[k].m) > 0) return { verdict: 'separable', steps: k }
    const r = path[k].r
    const c = solve(G, G.map((_, j) => S.reduce((s, x, i) => s + r[i] * x[j], 0)))
    if (c && r.every((v, i) => v - dot(S[i], c) > 1e-9)) return { verdict: 'overlapping', steps: k }
  }
  return { verdict: 'undecided', steps: path.length - 1 }
}
