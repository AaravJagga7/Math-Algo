// Checks the browser solvers against the Python results in ../results.txt and the LP-confirmed verdicts.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { loadData, design, newton, gradientDescent, certify, eigenvalues, evaluate, sigmoid } from './src/math.js'

const data = loadData(readFileSync(new URL('../data/pima-indians-diabetes.csv', import.meta.url), 'utf8'))
const { y } = data
const ALL = [0, 1, 2, 3, 4, 5, 6, 7]
const X = design(data, ALL)
const close = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`)

test('data', () => { assert.equal(data.n, 768); assert.equal(y.reduce((a, b) => a + b), 268) })

test('glucose-only steps match the worked example', () => {
  const p = newton(design(data, [1]), y)
  close(p[0].g[0], 116, 1e-9); close(p[0].g[1], -170.7968353540654, 1e-9)
  close(p[1].b[1], 0.88956685, 1e-8); close(p[1].H[0][1], 20.37638, 1e-5)
  close(p[3].loss, 404.359849, 1e-6)
})

test('full model: iterations, loss, coefficients', () => {
  const p = newton(X, y)
  assert.equal(p.length - 1, 5); close(p.at(-1).loss, 361.722689, 1e-6)
  ;[-0.8711, 0.4148, 1.1235, -0.2572, 0.0099, -0.1372, 0.7068, 0.313, 0.1747].forEach((v, i) => close(p.at(-1).b[i], v, 6e-5))
  const { path, L } = gradientDescent(X, y)
  assert.equal(path.length - 1, 91); close(L, 402.12094949545076, 1e-8)
  close(eigenvalues(p.at(-1).H)[0], 46.747742, 1e-5)
})

test('separability verdicts for the first m patients', () => {
  for (let m = 10; m <= 40; m++)
    assert.equal(certify(X.slice(0, m), y.slice(0, m)).verdict, m <= 17 ? 'separable' : 'overlapping', `m=${m}`)
})

test('separable loss is divided by e per step', () => {
  const p = newton(X.slice(0, 17), y.slice(0, 17), { rtol: 0, maxIter: 25 })
  close(p[25].loss / p[24].loss, Math.exp(-1), 1e-4); close(Math.min(...p[25].m), 21.328, 1e-2)
})

test('one-weight demo: both methods lower the error at every jump, from every slider position', () => {
  const X1 = design(data, [1]), A = newton(X1, y, { rtol: 1e-12 }).at(-1).b
  for (let i = -10; i <= 24; i++)
    for (const newtonStep of [true, false]) {
      let b = i / 10, e = evaluate(X1, y, [A[0], b]), jumps = 0
      while (Math.abs(e.g[1]) > 1e-3 && jumps < 60) {
        b -= e.g[1] / (newtonStep ? e.H[1][1] : 192)
        const n = evaluate(X1, y, [A[0], b])
        assert.ok(n.loss <= e.loss + 1e-9, `start ${i / 10}, newton ${newtonStep}`)
        e = n; jumps++
      }
      close(b, A[1], 1e-4)
    }
})

test('browser formula matches the Python model (values from /api/predict)', async () => {
  const { contributions } = await import('./src/api.js')
  const { model } = JSON.parse(readFileSync(new URL('../backend/model.json', import.meta.url)))
  const parts = contributions(model, [6, 148, 72, 35, 0, 33.6, 0.627, 50])
  const p = sigmoid(model.coef[0] + parts.reduce((a, b) => a + b, 0))
  assert.ok(Math.abs(p - 0.7112046607852713) < 1e-12)
  assert.ok(Math.abs(parts[4] - 0.024450349714687056) < 1e-12)
})
