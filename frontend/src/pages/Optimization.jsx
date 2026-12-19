import {useState} from 'react'
import {Fields, Raw, Matrix} from '../components/Results.jsx'
import {useData} from '../services/api.js'

export default function Optimization({fit,landscape,states,status}) {
  const [source,choose] = useState('E08')
  const [method,pick] = useState(0)
  const [step,move] = useState(0)
  const {data,error} = useData(source==='E08'?null:'artifacts/'+source)
  const runs = source==='E08' ? (fit?[fit]:[]) : data?.result[0].runs || []
  const run = runs[method]
  const row = run?.trace[step]
  return <><label>Trace source<select value={source} onChange={e=>{choose(e.target.value);pick(0);move(0)}}>
    {['E08','E01','E02'].map(k=><option key={k} value={k}>{k} · {states[k]}</option>)}</select></label>
    {!run ? <p>{error || (source==='E08'?status:'Loading…')}</p> : <>
      <label>Optimizer<select value={method} onChange={e=>{pick(+e.target.value);move(0)}}>{runs.map((r,i)=><option key={i} value={i}>{r.method}</option>)}</select></label>
      <Fields data={run}/><Fields data={run.counts}/>
      {row && <><label>Iteration {step} of {run.trace.length-1}<input type="range" min="0" max={run.trace.length-1} value={step} onChange={e=>move(+e.target.value)}/></label>
      <Fields data={row}/><Raw data={row.beta} title="Coefficient vector"/></>}
      {source==='E08' && landscape && <><h2>Loss slice</h2><p>Offsets from the fitted intercept and first slope. All other coefficients stay fixed. Full optimization steps can leave this slice.</p>
        <Matrix values={landscape.loss}/><Raw data={landscape}/></>}</>}
    </>
}
