import {useEffect,useRef,useState} from 'react'
import {api} from '../services/api.js'
import {Bars,Comparison,Notice,fmt,percent} from '../components/Results.jsx'
import {term} from '../services/labels.js'
import {example,unit,name,increment,payload,dragValue,directParts,radius,logistic,validateAnswer} from '../services/prediction.js'

function Sigmoid({answer}){
  const limit=Math.max(6,Math.ceil(Math.abs(answer?.logit||0)+1))
  const X=z=>245+188*z/limit, Y=p=>177-150*p
  const path=Array.from({length:321},(_,i)=>{
    const z=limit*(i/160-1)
    return X(z)+','+Y(logistic(z))
  })
  return <figure className="sigmoid"><figcaption>Logistic function</figcaption>
    <svg viewBox="0 0 460 225" role="img" aria-label="Logistic function from dimensionless logit to probability">
      <text x="57" y="16">Probability</text>
      {[0,.25,.5,.75,1].map(p=><g key={p}><line x1="57" x2="433" y1={Y(p)} y2={Y(p)} className="grid"/>
        <text x="47" y={Y(p)+4} textAnchor="end">{p}</text></g>)}
      {[-limit,-limit/2,0,limit/2,limit].map(z=><text key={z} x={X(z)} y="195" textAnchor="middle">{z}</text>)}
      <line x1="245" x2="245" y1="27" y2="177" className="grid"/>
      <polyline points={path.join(' ')} stroke="var(--blue)" strokeWidth="2.6" fill="none"/>
      <text x="245" y="218" textAnchor="middle">Logit (dimensionless)</text>
      {answer&&<g className="actual"><path d={'M57 '+Y(answer.probability)+' H'+X(answer.logit)+' V177'} stroke="var(--red)" strokeDasharray="4 4" fill="none"/>
        <circle cx={X(answer.logit)} cy={Y(answer.probability)} r="6" fill="var(--red)"><title>{fmt(answer.logit)} → {fmt(answer.probability)}</title></circle></g>}
    </svg></figure>
}

// Adapted from the original eight-petal control. The transparent target stays
// draggable for a zero or excluded term and carries no quantitative encoding.
function Flower({schema,values,answer,change}){
  const drag=useRef(null)
  const [active,set]=useState(null)
  const parts=directParts(schema,answer?.terms||[])
  const max=Math.max(...parts.map(Math.abs))
  return <>
    <svg className="flower" viewBox="0 0 400 326" aria-label="Drag measurements horizontally or adjust using arrow keys">
      {schema.map((f,j)=>{
        const angle=(j-2)*Math.PI/4, dx=Math.cos(angle),dy=Math.sin(angle)
        const x=200+86*dx,y=162+86*dy,part=parts[j]
        const v=values[f.key], missing=f.optional&&(v===''||Number(v)===0)
        const text=term(f.key,true)
        return <g key={f.key} className="petal" tabIndex="0" role="slider" aria-label={name(f.key)}
          aria-valuemin={f.limits[0]} aria-valuemax={f.limits[1]} aria-valuenow={Number(v)}
          aria-valuetext={missing?'Missing':v+' '+unit(f)} onFocus={()=>set(j)} onBlur={()=>set(null)}
          onPointerEnter={()=>{if(!drag.current)set(j)}} onPointerLeave={()=>{if(!drag.current)set(null)}}
          onKeyDown={e=>{
            if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return
            e.preventDefault()
            const sign=['ArrowRight','ArrowUp'].includes(e.key)?1:-1
            change(f.key,String(+Math.min(f.limits[1],Math.max(f.limits[0],Number(v)+sign*increment(f.key))).toFixed(3)),true)
          }}
          onPointerDown={e=>{e.currentTarget.setPointerCapture(e.pointerId);drag.current={x:e.clientX,v};set(j)}}
          onPointerMove={e=>{
            if(!drag.current)return
            const value=dragValue(f,drag.current.v,e.clientX-drag.current.x)
            if(value!==v && (e.clientX!==drag.current.x || v!==drag.current.v))change(f.key,value,true)
          }}
          onPointerUp={()=>{drag.current=null}} onPointerCancel={()=>{drag.current=null;set(null)}}>
          <circle cx={x} cy={y} r="32" fill="var(--surface)" stroke={active===j?'white':'#505050'}/>
          {part!=null&&<circle cx={x} cy={y} r={radius(part,max)} fill={part<0?'var(--blue)':'var(--red)'}/>}
          <text x={200+dx*142} y={167+dy*141} textAnchor="middle">{text}</text>
          <text x={x} y={y+4} textAnchor="middle" className={Math.abs(part)>.38*max?'value darkText':'value'}>{missing?'—':v}</text>
        </g>
      })}
      <circle cx="200" cy="162" r="51" className="core"/>
      <text x="200" y="170" textAnchor="middle" className="pct">{answer?percent(answer.probability):'—'}</text>
    </svg>
    <p className="petal-info">{active==null?'Drag a bubble left or right to adjust a measurement.':
      name(schema[active].key)+' · '+(values[schema[active].key]||'Missing')+' '+unit(schema[active])+(answer?' · Direct contribution '+(parts[active]===null?'excluded':fmt(parts[active])):'')}</p>
  </>
}

export default function Predict({schema,available,request,state}){
  const [values,edit]=useState(example),[answer,set]=useState(null),[error,fail]=useState('')
  const [busy,wait]=useState(false)
  const seq=useRef(0),timer=useRef(),live=useRef(false)
  function invalidate(){
    seq.current++
    clearTimeout(timer.current)
  }
  useEffect(()=>()=>invalidate(),[])
  async function predict(fields){
    invalidate()
    const id=seq.current
    set(null);fail('');wait(true)
    try{
      const input=payload(schema,fields)
      const result=await api('studio/predict',input)
      if(id===seq.current){set(validateAnswer(result));live.current=true}
    }catch(e){
      if(id===seq.current){
        if(e.kind==='network'||e.kind==='server') fail('Unable to connect. Try again.')
        else if(e.kind==='missing'||e.kind==='outdated') fail('Model unavailable.')
        else if(e.kind==='invalid') fail('Please check the measurement.')
        else fail(e.message||'Unable to complete prediction.')
      }
    }finally{if(id===seq.current)wait(false)}
  }
  function change(key,value,drag=false){
    const next={...values,[key]:value}
    invalidate();edit(next);fail('');set(null);wait(false)
    if(drag&&live.current&&available)timer.current=setTimeout(()=>predict(next),170)
  }
  function reset(){
    invalidate();live.current=false;edit(example);set(null);fail('');wait(false)
  }
  return <div id="predict">
    <div className="split">
      <div className="panel">
        <h3>Example measurements</h3>
        <form noValidate onSubmit={e=>{e.preventDefault();predict(values)}}>
          {schema.map(f=><div className="measurement" key={f.key}>
            <label htmlFor={f.key}>{name(f.key)}<small>{unit(f)}</small></label>
            {f.optional&&<label className="missing"><input type="checkbox" checked={values[f.key]===''}
              aria-label={'Missing '+name(f.key)} onChange={e=>change(f.key,e.target.checked?'':example[f.key])}/> Missing</label>}
            <input type="number" id={f.key} name={f.key} required={!f.optional} value={values[f.key]} placeholder="Missing"
              min={f.limits[0]} max={f.limits[1]} step={f.key==='pregnancies'?1:'any'} onChange={e=>change(f.key,e.target.value)}/>
          </div>)}
          <p className="note">Blank or zero optional measurements use fitted imputation. Zero pregnancies is valid.</p>
          <div className="row"><button className="primary" disabled={!available||busy}>{busy?'Predicting…':'Predict'}</button>
            <button type="button" onClick={reset}>Reset</button></div>
          {!available&&<Notice request={request} state={state} what="Model"/>}
          {error&&<p role="alert">{error}</p>}
        </form>
      </div>
      <div className="panel">
        <Flower {...{schema,values,answer,change}}/>
        {answer&&<div aria-live="polite" className="estimate">
          <b>Positive outcome · {percent(answer.probability,2)}</b>
          <p>{answer.classification?'Positive':'Negative'} classification · threshold {percent(answer.threshold,0)} · logit {fmt(answer.logit)}</p>
          {Object.entries(answer.imputed_values).map(([key,v])=><p key={key}>{name(key)} · {answer.imputation} {fmt(v)} {unit(schema.find(f=>f.key===key))}</p>)}
          {!!answer.outside.length&&<p>Outside training range · {answer.outside.map(name).join(', ')}</p>}
        </div>}
        <Sigmoid answer={answer}/>
      </div>
    </div>
    {answer&&<>
      <p className="verdict">Estimated outcome probability from the fitted model. This is not a medical diagnosis and does not establish future disease onset.</p>
      <div className="split">
        <div><Bars signed title="Additive logit contributions · dimensionless" entries={[['Intercept',answer.intercept],...answer.terms.map(t=>[term(t.feature),t.contribution])]}/>
          <p>Blue decreases the logit and orange increases it. Bubble area reflects direct terms; derived terms are shown separately.</p></div>
        <div><Bars signed title="Local probability change per input unit" entries={schema.filter(f=>answer.sensitivity[f.key]!=null).map(f=>[name(f.key)+' / '+unit(f),answer.sensitivity[f.key]])}/>
          <Bars signed title="Finite changes in probability" entries={Object.entries(answer.contrasts).map(([k,v])=>[name(k)+' '+(v.change>0?'+1':'−1')+(k==='age'?' year':''),v.difference])}/></div>
      </div>
      <details><summary>Calculation trace</summary>
        <p>Intercept {fmt(answer.intercept)} · total logit {fmt(answer.logit)} · probability {fmt(answer.probability)}</p>
        <Comparison title="Term-by-term calculation" headers={['Term','Group','Transformed','Center','Scale','Value','Coefficient','Contribution']}
          rows={answer.terms.map(t=>[term(t.feature),t.feature.endsWith('²')?'Polynomial':t.feature.startsWith('log1p')?'Logarithmic':t.group,t.transformed,t.center,t.scale,t.value,t.coefficient,t.contribution])}/>
      </details>
    </>}
  </div>
}
