import {useState} from 'react'
import {api} from '../services/api.js'
import {Fields} from '../components/Results.jsx'

export default function Predict({schema,available}) {
  const [answer,set] = useState(null)
  const [busy,wait] = useState(false)
  async function submit(e) {
    e.preventDefault()
    const input = Object.fromEntries([...new FormData(e.target)].map(([k,v])=>[k,v===''?null:Number(v)]))
    wait(true)
    try {set(await api('studio/predict',input))} catch(e) {set({error:e.message})} finally {wait(false)}
  }
  return <><p>Leave unmeasured optional fields blank. Zero in those fields also triggers imputation.</p>
    {!available && <p role="status">Selection not run or unavailable · E08 required</p>}
    <form onSubmit={submit} onChange={()=>set(null)}><fieldset disabled={busy}>{schema.map(f=>
      <label key={f.key}>{f.name} · {f.unit}<input type="number" name={f.key} required={!f.optional} min={f.limits[0]} max={f.limits[1]}
        placeholder={f.optional?'Optional':'Required'} step={f.key==='pregnancies'?1:'any'}/></label>)}</fieldset>
      <button disabled={!available||busy}>{busy?'Computing…':'Explain prediction'}</button></form>
    <div aria-live="polite">{answer?.error || (answer && <><Fields data={answer}/>
      {answer.outside.length>0 && <p>Outside training range · {answer.outside.join(', ')}</p>}
      <Fields data={answer.imputed}/><h2>Additive logit terms</h2>
      {answer.terms.map(t=><Fields key={t.feature} data={t}/>)}
      <h2>Local probability change per unit</h2><p>Undefined for missing values and discrete counts or ages. Associations do not establish causality.</p>
      <Fields data={answer.sensitivity}/></>)}</div></>
}
