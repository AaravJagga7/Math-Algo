import {useState} from 'react'
import {api} from '../services/api.js'
import {Fields, Bars, fmt} from '../components/Results.jsx'

export default function Predict({schema,available,status}) {
  const [answer,set] = useState(null)
  const [busy,wait] = useState(false)
  async function submit(e) {
    e.preventDefault()
    const input = Object.fromEntries([...new FormData(e.target)].map(([k,v])=>[k,v===''?null:Number(v)]))
    wait(true)
    try {set(await api('studio/predict',input))} catch(e) {set({error:e.message})} finally {wait(false)}
  }
  return <><p>Leave unmeasured optional fields blank. Zero in those fields also triggers imputation.</p>
    {!available && <p role="status">E08 required · {status}</p>}
    <form onSubmit={submit} onChange={()=>set(null)}><fieldset disabled={busy}>{schema.map(f=>
      <label key={f.key}>{f.name} · {f.unit}<input type="number" name={f.key} required={!f.optional} min={f.limits[0]} max={f.limits[1]}
        placeholder={f.optional?'Optional':'Required'} step={f.key==='pregnancies'?1:'any'}/></label>)}</fieldset>
      <button disabled={!available||busy}>{busy?'Computing…':'Explain prediction'}</button></form>
    <div aria-live="polite">{answer?.error || (answer && <>
      <article className="estimate"><div><small>Estimated model probability</small><h2>{(100*answer.probability).toFixed(2)}%</h2></div>
        <div>Class {answer.classification} · threshold {answer.threshold}<br/>Logit {fmt(answer.logit)}</div></article>
      <p>Selected model · {answer.model_id}</p>
      {answer.outside.length>0 && <p>Outside training range · {answer.outside.join(', ')}</p>}
      {Object.entries(answer.imputed).map(([k,v])=><p key={k}>{k} · {v} → {answer.imputation} {fmt(answer.imputed_values[k])}</p>)}
      <h2>Additive logit terms</h2>
      <Bars title="Signed contribution to log-odds" entries={[['Intercept',answer.intercept],...answer.terms.map(t=>[t.feature,t.contribution])]}/>
      <details><summary>Transformation trace</summary><Fields data={Object.fromEntries(answer.input_order.map((k,i)=>[k,answer.original[i]??'Missing']))}/>
        <p>Value = (transformed − center) / scale. Contribution = coefficient × value.</p>
        {answer.terms.map(t=><Fields key={t.feature} data={t}/>)}</details>
      <h2>Local probability change per unit</h2><p>Undefined for missing values and discrete counts or ages. Associations do not establish causality.</p>
      <Bars title="Local derivative · probability per original unit" entries={Object.entries(answer.sensitivity).filter(([,v])=>v!=null)}/>
      <Bars title="Discrete changes · probability difference" entries={Object.entries(answer.contrasts).map(([k,v])=>[k+' '+(v.change>0?'+1':'−1'),v.difference])}/></>)}</div></>
}
