import { useEffect, useState } from 'react'
import { useTrained } from './api.js'
import Predict from './Predict.jsx'
import Maths from './Maths.jsx'
import Jump from './Jump.jsx'
import Valley from './Valley.jsx'
import Steps from './Steps.jsx'
import Race from './Race.jsx'
import Separable from './Separable.jsx'

const NAV = [['predict', 'Predict'], ['maths', 'Maths'], ['jump', 'One jump'], ['steps', 'Steps'], ['race', 'Race'], ['separable', 'Separable']]

/** The section currently in the upper part of the window. */
function useActive() {
  const [id, setId] = useState(null)
  useEffect(() => {
    const io = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && setId(e.target.id)), { rootMargin: '-25% 0px -70% 0px' })
    NAV.forEach(([n]) => io.observe(document.getElementById(n)))
    return () => io.disconnect()
  }, [])
  return id
}

export default function App() {
  const active = useActive()
  const saved = useTrained()
  const results = saved ? [
    ['Patients', saved.data.patients],
    ['Newton steps', saved.model.newton_steps],
    ['Holdout accuracy at 0.5', (100 * saved.test.at_half.accuracy).toFixed(1) + '%'],
  ] : []
  return (
    <>
      <nav>
        <a className="mark" href="#top">Newton<br />on diabetes</a>
        {NAV.map(([id, t]) => <a key={id} href={`#${id}`} aria-current={id === active ? 'true' : undefined}>{t}</a>)}
      </nav>
      <header id="top">
        <h1>Predicting diabetes with Newton's method</h1>
        <Valley />
        <dl className="results">{results.map(([t, v]) => <div key={t}><dt>{t}</dt><dd>{v}</dd></div>)}</dl>
      </header>
      <main><Predict /><Maths /><Jump /><Steps /><Race /><Separable />
        <section id="quality">
          <h2>How good is the model?</h2>
          <p>Legacy holdout results appear above when the saved lesson model is available. <a href="/">Return to Curvance</a></p>
        </section>
      </main>
      <footer>Data: Pima Indians Diabetes dataset. All patients are women of Pima heritage aged 21 or over, so the model should not be applied to other groups.</footer>
    </>
  )
}
