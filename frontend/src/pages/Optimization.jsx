import {useState} from 'react'
import {Fields, Bars, Chart, Matrix, fmt} from '../components/Results.jsx'
import {useData} from '../services/api.js'

export function Convergence({runs}){
  const [metric,set]=useState('loss')
  const time=metric==='time'
  const gradient=metric==='gradient'
  return <><label>Trajectory<select value={metric} onChange={e=>set(e.target.value)}>
    <option value="loss">Objective vs iteration</option><option value="gradient">Gradient norm vs iteration</option>
    <option value="time">Objective vs elapsed time</option></select></label>
    <Chart title="Optimizer comparison" x={time?'Traced elapsed time (s)':'Accepted iterations'}
      y={gradient?'log₁₀ ‖gradient‖∞ · positive only':'Penalized mean loss'}
      series={runs.map(r=>({name:r.method,points:r.trace.map(t=>[time?t.seconds:t.iteration,gradient?Math.log10(t.gradient):t.loss])}))}/>
    {runs.map(r=><article key={r.method}><b>{r.method} · {r.status}</b><span>{r.final?.iteration} steps · loss {fmt(r.final?.loss)}</span></article>)}</>
}

export function Curvature({fit,diagnostics,features}){
  const points=fit.checkpoints||[]
  const [i,pick]=useState(points.length-1)
  const item=points[i], d=item?.diagnostics||diagnostics
  const labels=['Intercept',...features]
  return <>{points.length>0 && <label>Optimization checkpoint<select value={i} onChange={e=>pick(+e.target.value)}>
    {points.map((p,j)=><option key={j} value={j}>Iteration {p.iteration} · {p.status}</option>)}</select></label>}
    {d && <><Fields data={d}/><Matrix values={d.matrix} labels={labels} title="Analytical Hessian"/>
      <Bars title="Eigenvalue spectrum" entries={d.spectrum.map((v,j)=>['λ '+(j+1),v])}/></>}
    {item && <><Fields data={item}/>
      {item.approximation && <Matrix values={item.approximation} labels={labels} title="Finite-difference Hessian"/>}
      {['beta','gradient','direction','correction'].map(key=>item[key]&&<details key={key}><summary>{key}</summary>
        <Bars title={key} entries={item[key].map((v,j)=>[labels[j],v])}/></details>)}
      <p>Direction is the accepted correction divided by step size. Predicted reduction uses the local quadratic approximation. Actual reduction uses consecutive objective values.</p></>}
  </>
}

export default function Optimization({fit,landscape,states,status,features}){
  const [source,choose]=useState('E08')
  const [method,pick]=useState(0)
  const [step,move]=useState(0)
  const {data,error}=useData(source==='E08'?null:'views/'+source)
  const runs=source==='E08'?(fit?[fit]:[]):data?.cases[0].runs||[]
  const run=runs[method], row=run?.trace[step]
  const names=source==='E08'?features:data?.cases[0].preprocessing?.features
  return <><label>Trace source<select value={source} onChange={e=>{choose(e.target.value);pick(0);move(0)}}>
    {['E08','E01','E02'].map(k=><option key={k} value={k}>{k} · {states[k]}</option>)}</select></label>
    {!run?<p>{error || (source==='E08'?status:'Loading…')}</p>:<>
      <Convergence runs={runs}/>
      <label>Inspect optimizer<select value={method} onChange={e=>{pick(+e.target.value);move(0)}}>{runs.map((r,i)=><option key={i} value={i}>{r.method}</option>)}</select></label>
      <h2>Evaluation counts</h2><Fields data={run.counts}/>
      {row && <><label>Iteration {step} of {run.trace.length-1}<input type="range" min="0" max={run.trace.length-1} value={step} onChange={e=>move(+e.target.value)}/></label>
        <Fields data={row}/><Bars title="Coefficient vector" entries={row.beta.map((v,i)=>[i?names?.[i-1]||i:'Intercept',v])}/></>}
      {!!run.checkpoints?.length && names && <details><summary>Inspect directions and curvature</summary><Curvature key={source+method} fit={run} features={names}/></details>}
      {source==='E08' && landscape && <><h2>Loss slice</h2><p>Rows vary {features[0]} from {fmt(landscape.reference[1])}. Columns vary intercept from {fmt(landscape.reference[0])}. Other coefficients stay fixed at the fitted model. The full-dimensional path is shown separately above.</p>
        <Matrix values={landscape.loss} title="Objective by coefficient offsets" labels={landscape.offsets.map(fmt)}/></>}
    </>}
  </>
}
