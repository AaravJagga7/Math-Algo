import {useState} from 'react'
import {Fields, Raw, Matrix, fmt} from '../components/Results.jsx'
import {useData} from '../services/api.js'
import Predict from './Prediction.jsx'
import Optimization from './Optimization.jsx'

const experiments = ['Shared benchmark','Stabilization','Dimension scaling','Sample scaling','Separation','Collinearity','Difference steps','Model selection','Regularization','Initialization','Imputation','Calibration']

const available = state => ['Available','Contains failures'].includes(state)

function Configuration({id}) {
  const [open,setOpen] = useState(false)
  const {data,error} = useData(open?'configuration/'+id:null)
  return <details onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary>{id} · Saved configuration</summary>
    {error || (data ? <pre>{JSON.stringify(data,null,2)}</pre> : 'Loading…')}
  </details>
}

function Regularization({state}) {
  const {data,error} = useData(available(state)?'artifacts/E09':null)
  return <><h2>Regularization · M1</h2>
    {data ? data.result.map(({cv,fit,norm,curvature})=>
      <details key={cv.lam}><summary>λ {cv.lam} · {fit.status} · CV loss {fmt(cv.log_loss)}</summary>
        <Fields data={cv}/><Fields data={{fit:fit.status,coefficient_norm:norm,condition:curvature?.condition ?? null}}/>
      </details>) : <p>E09 · {error || (available(state)?'Loading…':state)}</p>}
  </>
}

export default function Dashboard({health,states,page}) {
  const selected = useData(page<=5 && page!==1 && available(states.E08)?'training':null)
  const evaluation = useData([0,5].includes(page) && available(states.E08) && available(states.E12)?'evaluation':null)
  const m = selected.data
  const status = selected.error || (available(states.E08)?'Loading…':states.E08)
  const scores = evaluation.data ? <Fields data={evaluation.data}/> : <p>Holdout · {evaluation.error ||
    (!available(states.E12)?states.E12:!available(states.E08)?'E08 required':'Loading…')}</p>
  switch(page) {
    case 0: return <><h2>Pima Indians Diabetes</h2><Fields data={{records:health.rows,predictors:health.schema.length,target:health.target,selection:states.E08}}/>
      <h2>Locked evaluation</h2>{scores}<h2>Source fingerprint · SHA-256</h2><code>{health.hash}</code></>
    case 1: return <><p>Missing counts follow the five zero-coded measurement fields. Units describe the original measurements.</p>
      {health.schema.map(f=><Fields key={f.key} data={{feature:f.name,unit:f.unit,missing:f.missing,zero:f.optional?'Impute':'Recorded'}}/>)}
      <p>Team exploratory analysis · {states.EDA || 'Not run'}</p>{states.EDA==='Available' && <a href="/api/artifacts/EDA">Open team EDA</a>}</>
    case 2: return <Predict schema={health.schema} available={!!m}/>
    case 3: return <Optimization states={states} status={status} fit={m?.fit} landscape={m?.landscape}/>
    case 4: return m ? <><Fields data={m.curvature}/><Fields data={m.fit.final}/><h2>Hessian · teal positive, orange negative</h2>
      <Matrix values={m.curvature.matrix}/><Raw data={m.curvature.matrix} title="Matrix entries"/><h2>Eigenvalues</h2><Fields data={m.curvature.spectrum}/></> : status
    case 5: return <>{m ? <><Fields data={m.model}/><Raw title="Fitted transformations and coefficients" data={m.model}/>{scores}
      <h2>Five-fold candidates</h2><p>Training folds only · mean log loss · near-tie margin 0.0001</p>
      {m.search.map(c=><details key={c.name+c.lam}><summary>{c.name} · λ {c.lam} · {c.status} · loss {fmt(c.log_loss)}</summary><Fields data={c}/></details>)}</> : status}
      <Regularization state={states.E09}/></>
    case 6: return experiments.map((title,i)=>{
      const key='E'+String(i+1).padStart(2,'0')
      return <article key={key}><b>{key}　{title}</b>{['Available','Contains failures'].includes(states[key])?<a href={'/api/artifacts/'+key}>{states[key]} ↗</a>:states[key]}</article>
    })
    default: return <><p>Use the repository root. Run E08 before E12 and review the locked model before evaluation.</p><code>{health.hash}</code>
      {Object.entries(states).filter(([k])=>k!=='EDA').map(([k,v])=><div key={k}><article><code>python -m backend.research {k}</code>
      {available(v)?<a download={k+'.json'} href={'/api/artifacts/'+k}>Download JSON</a>:v}</article>
      {available(v) && <Configuration id={k}/>}</div>)}
      <p>Each JSON includes configuration, seed, runtime environment and data fingerprint.</p></>
  }
}
