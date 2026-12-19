import { useMemo, useState } from 'react'
import { FEATURES, design, eigenvalues, gradientDescent, newton, norm } from './math.js'
import { data, ALL } from './data.js'
import { LineChart, Stat, M } from './ui.jsx'

export default function Race() {
  const [cols, setCols] = useState(ALL)
  const run = useMemo(() => {
    const X = design(data, cols)
    const best = newton(X, data.y, { rtol: 1e-12 }).at(-1)
    const N = newton(X, data.y)
    const G = gradientDescent(X, data.y)
    const dist = (b) => norm(b.map((v, i) => v - best.b[i]))
    return { nw: N.map((e) => dist(e.b)), gd: G.path.map(dist), rate: 1 - eigenvalues(best.H)[0] / G.L }
  }, [cols])
  const toggle = (j) => setCols(cols.includes(j) ? cols.filter((c) => c !== j) : [...cols, j].sort())
  const a = run.nw.length - 1, b = run.gd.length - 1
  return (
    <section id="race">
      <h2>Newton against gradient descent</h2>
      <p>Choose which measurements the model may use. Both methods start from zero and stop when the gradient is a millionth of its starting size.</p>
      <fieldset className="chips"><legend>Features</legend>
        {FEATURES.map((f, j) => <label key={f.name}><input type="checkbox" checked={cols.includes(j)} disabled={cols.length === 1 && cols.includes(j)} onChange={() => toggle(j)} />{f.name}</label>)}
      </fieldset>
      <dl className="stats wide">
        <Stat label="Newton">{a} iterations</Stat>
        <Stat label="Gradient descent">{b} iterations</Stat>
        <Stat label="Predicted error factor per gradient step">{run.rate.toFixed(4)}</Stat>
      </dl>
      <LineChart title="Distance to the solution, ‖β − β*‖" logX series={[
        { name: 'Newton', color: 'var(--newton)', values: run.nw }, { name: 'Gradient descent', color: 'var(--gd)', values: run.gd }]} />
      <p>Newton's curve bends down ever more steeply because its error is squared. Add features and gradient descent usually slows, because <M>{'\\lambda_{\\min}(H)/L'}</M> gets smaller. Newton hardly notices. (The horizontal axis is compressed so both fit.)</p>
      <h3>Beyond eight features</h3>
      <p>Products of the real measurements, such as glucose × BMI, give larger models. These are recorded results from the Python program, with ridge penalty <M>\lambda=1</M>. Times are in milliseconds.</p>
      <div className="scroll"><table>
        <thead><tr><th>Features</th><th>Newton iterations</th><th>Newton</th><th>IRLS</th><th>Newton, finite-difference H</th><th>Gradient descent iterations</th><th>Gradient descent</th></tr></thead>
        <tbody>{[[8, 5, 0.45, 0.71, 2.27, 88, 2.0], [44, 6, 0.72, 3.72, 12.5, 1035, 24.1], [164, 8, 2.87, 30.9, 100, 22048, 829], [494, 10, 20.4, 188, 787, 76180, 6068]].map((r) =>
          <tr key={r[0]}>{r.map((v, i) => <td key={i}>{v.toLocaleString('en', { minimumFractionDigits: [2, 3, 4, 6].includes(i) && v < 10 ? 2 : 0 })}</td>)}</tr>)}</tbody>
      </table></div>
    </section>
  )
}
