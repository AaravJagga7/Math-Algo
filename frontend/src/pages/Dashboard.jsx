import {useState} from 'react'
import {Fields, Bars, fmt} from '../components/Results.jsx'
import {useData} from '../services/api.js'
import Predict from './Prediction.jsx'
import Optimization,{Curvature} from './Optimization.jsx'
import Data from './Data.jsx'
import Evaluation from './Evaluation.jsx'
import Research,{ModelPaths} from './Research.jsx'

const available = state => ['Available','Contains failures'].includes(state)

function Configuration({id}) {
  const [open,setOpen] = useState(false)
  const {data,error} = useData(open?'configuration/'+id:null)
  return <details onToggle={e=>setOpen(e.target.open)}>
    <summary>{id} · Saved configuration</summary>
    {error || (data ? <><Fields data={data}/><pre>{JSON.stringify(data,null,2)}</pre></> : 'Loading…')}
  </details>
}

function Regularization({state}){
  const {data,error}=useData(available(state)?'views/E09':null)
  return <><h2>Regularization · M1</h2>{data?<ModelPaths data={data}/>:<p>E09 · {error || (available(state)?'Loading…':state)}</p>}</>
}

export default function Dashboard({health,states,page}) {
  const selected = useData(page<=5 && page!==1 && available(states.E08)?'training':null)
  const evaluation = useData([0,5].includes(page) && available(states.E08) && available(states.E12)?'views/E12':null)
  const m = selected.data
  const status = selected.error || (available(states.E08)?'Loading…':states.E08)
  const held=evaluation.data
  const pending=<p role="status">Holdout · {evaluation.error || (!available(states.E12)?states.E12:!available(states.E08)?'E08 required':'Loading…')}</p>
  switch(page) {
    case 0: return <><h2>Pima Indians Diabetes</h2>
      <Fields data={{records:health.rows,predictors:health.schema.length,target:health.target,selection:states.E08}}/>
      {m?<><h2>Selected model · {m.model.name}</h2><Fields data={{optimizer:m.fit.method,iterations:m.fit.final.iteration,lambda:m.model.lam,threshold:m.model.threshold,imputation:m.model.impute}}/>
        <p>{m.model.features.join(' · ')}</p><Configuration id="E08"/></>:<p>Training · {status} · Generate E08 to enable predictions.</p>}
      <h2>Locked evaluation</h2>{held?<><Bars title="Holdout scores · fraction" entries={['accuracy','balanced_accuracy','auc','f1'].map(k=>[k,held.metrics[k]])}/>
        <Fields data={{log_loss:held.metrics.log_loss,brier:held.metrics.brier}}/></>:pending}
      <h2>Source fingerprint · SHA-256</h2><code>{health.hash}</code></>
    case 1: return <Data schema={health.schema} state={states.EDA}/>
    case 2: return <Predict schema={health.schema} available={!!m} status={status}/>
    case 3: return <Optimization states={states} status={status} fit={m?.fit} features={m?.model.features} landscape={m?.landscape}/>
    case 4: return m?<Curvature fit={m.fit} diagnostics={m.curvature} features={m.model.features}/>:status
    case 5: return <>{m?<><h2>Selected · {m.model.name}</h2><Fields data={m.model}/>
      <Bars title="Selected coefficients" entries={m.model.features.map((n,i)=>[n,m.model.beta[i+1]])}/>
      <h2>Development · five-fold validation</h2><p>{m.selection||'Pooled log loss · near-tie margin 0.0001'}</p>
      <Bars title="Lowest valid log loss per representation" entries={[...new Set(m.search.map(c=>c.name))].map(n=>[n,m.search.filter(c=>c.name===n&&c.status==='converged').sort((a,b)=>a.log_loss-b.log_loss)[0]?.log_loss])}/>
      {m.search.map(c=><details key={c.name+c.lam}><summary>{c.name} · λ {c.lam} · {c.status} · loss {fmt(c.log_loss)}</summary><p>{c.features?.join(' · ')}</p><Fields data={c}/></details>)}</>:status}
      <Regularization state={states.E09}/>{held?<Evaluation data={held}/>:pending}</>
    case 6: return <Research states={states}/>
    default: return <><h2>Reproduce locally</h2><code>python -m scripts.research all --resume</code>
      <p>Review model choices before running. The suite locks E08 before evaluating E12. Archive incompatible runs explicitly.</p><code>{health.hash}</code>
      {Object.entries(states).map(([k,v])=><div key={k}><article><code>python -m scripts.research {k}</code>
      {available(v)?<a download={k+'.json'} href={'/api/artifacts/'+k}>Download {k}</a>:v}</article>
      {available(v) && k!=='EDA' && <Configuration id={k}/>}</div>)}</>
  }
}
