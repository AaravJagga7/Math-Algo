import {useState} from 'react'
import {Fields, Bars, Chart, Matrix, Notice, fmt, Comparison} from '../components/Results.jsx'
import {convergenceRows,methodName} from '../services/research.js'
import {status as statusLabel,term} from '../services/labels.js'
import {useData,available} from '../services/api.js'
import {useSteps} from '../hooks.js'

export function Stationarity({runs}){
  return <>
    <Comparison title="Final iterate diagnostics" headers={['Method','Status','Steps','Initial loss','Final loss','‖g‖∞','‖step‖₂','Min eigenvalue','κ₂(H)','Δ loss']}
      rows={convergenceRows(runs)}/>
    {runs.length>1 && <small>Δ loss is the excess over the lowest converged loss in this case. A dash means no valid comparison or an undefined value.</small>}
  </>
}

export function Convergence({runs}){
  const [metric,set]=useState('loss')
  const last=Math.max(0,...runs.map(r=>r.trace.length-1))
  const replay=useSteps(last,Math.max(12,Math.min(400,6500/Math.max(1,last))))
  const [started,show]=useState(false)
  const time=metric==='time'
  const gradient=metric==='gradient'
  return <><label>Trajectory<select value={metric} onChange={e=>set(e.target.value)}>
    <option value="loss">Objective vs iteration</option><option value="gradient">Gradient norm vs iteration</option>
    <option value="time">Objective vs elapsed time</option></select></label>
    <Chart title="Optimizer comparison" x={time?'Traced elapsed time (s)':'Accepted iterations'}
      y={gradient?'log₁₀ ‖gradient‖∞ · positive only':'Penalized mean loss'}
      series={runs.map(r=>({name:methodName(r.method),points:r.trace.slice(0,started?replay.k+1:undefined).map(t=>[time?t.seconds:t.iteration,gradient?Math.log10(t.gradient):t.loss])}))}/>
    <div className="row playback">
      <button className="primary" disabled={!last} onClick={()=>{show(true);replay.toggle()}}>{replay.playing?'Pause':started&&replay.k<last?'Resume':'Replay'}</button>
      <input aria-label="Replay accepted iterations" type="range" min="0" max={last} value={started?replay.k:last} onChange={e=>{show(true);replay.set(+e.target.value)}}/>
      <output>Step {started?replay.k:last} / {last}</output>
    </div>
    <Stationarity runs={runs}/>
    {runs.some(r=>r.timing)&&<Comparison title="Benchmark medians · converged runs"
      headers={['Method','Converged','Failed','Total (s)','Per accepted step (s)']}
      rows={runs.map(({method,timing})=>[methodName(method),timing?.successes,timing?.failures,
        timing?.seconds?.median,timing?.per_step?.median])}/>}
    <p>Convergence records a numerical stopping test. A small gradient suggests stationarity. For a convex objective a finite stationary point minimizes the loss, and strict convexity makes it unique. A positive minimum eigenvalue indicates local curvature. Separation can prevent a finite unregularized optimum.</p></>
}

export function Curvature({fit,diagnostics,features,landscape}){
  const points=fit.checkpoints||[]
  const [i,pick]=useState(points.length-1)
  const item=points[i], d=item?.diagnostics||diagnostics
  const labels=['Intercept',...features.map(f=>term(f))]
  return <>{points.length>0 && <label>Optimization checkpoint<select value={i} onChange={e=>pick(+e.target.value)}>
    {points.map((p,j)=><option key={j} value={j}>Iteration {p.iteration} · {statusLabel(p.status)}</option>)}</select></label>}
    {d && <><Fields data={{rank:d.rank,condition:d.condition,gradient_norm:d.gradient,fd_relative_error:d.fd_relative}}/><div className="split"><Matrix values={d.matrix} labels={labels} title="Analytical Hessian"/>
      <Bars title="Eigenvalue spectrum" entries={d.spectrum.map((v,j)=>['λ '+(j+1),v])}/></div></>}
    {landscape&&<><h3>Two-coordinate loss slice</h3>
      <p>Rows vary {term(features[0])} about {fmt(landscape.reference[1])}. Columns vary the intercept about {fmt(landscape.reference[0])}. All other coefficients stay fixed. The full optimizer path can leave this slice.</p>
      <Matrix values={landscape.loss} title="Mean objective at coefficient offsets" labels={landscape.offsets.map(fmt)}/></>}
    {item && <><Fields data={item}/>
      {item.approximation && <Matrix values={item.approximation} labels={labels} title="Finite-difference Hessian"/>}
      {['beta','gradient','direction','correction'].map(key=>item[key]&&<details key={key}><summary>{key}</summary>
        <Bars title={key} entries={item[key].map((v,j)=>[labels[j],v])}/></details>)}
      <p>Direction is the accepted correction divided by step size. Predicted reduction uses the local quadratic approximation. Actual reduction uses consecutive objective values.</p></>}
  </>
}

export default function Optimization({fit,states,request:selectedRequest,features}){
  const [source,choose]=useState(['E01','E02','E08'].find(k=>available(states[k]))||'E01')
  const [method,pick]=useState(0)
  const [step,move]=useState(0)
  const request=useData(source==='E08'||!available(states[source])?null:'views/'+source)
  const {data}=request
  const runs=source==='E08'?(fit?[fit]:[]):data?.cases[0].runs||[]
  const run=runs[method], row=run?.trace[step]
  const names=source==='E08'?features:data?.cases[0].preprocessing?.features
  return <><label>Trace source<select value={source} onChange={e=>{choose(e.target.value);pick(0);move(0)}}>
    {Object.entries({E01:'Shared benchmark',E02:'Stabilized methods',E08:'Selected model'}).map(([k,label])=><option key={k} value={k}>{label}</option>)}</select></label>
    {!run?<Notice request={source==='E08'?selectedRequest:request} state={states[source]} what="Optimization results"/>:<>
      <Convergence key={source} runs={runs}/>
      <label>Inspect optimizer<select value={method} onChange={e=>{pick(+e.target.value);move(0)}}>{runs.map((r,i)=><option key={i} value={i}>{methodName(r.method)}</option>)}</select></label>
      <h2>Evaluation counts</h2><Fields data={run.counts}/>
      {row && <><label>Iteration {step} of {run.trace.length-1}<input type="range" min="0" max={run.trace.length-1} value={step} onChange={e=>move(+e.target.value)}/></label>
        <Fields data={row}/><Bars title="Coefficient vector" entries={row.beta.map((v,i)=>[i?term(names?.[i-1]||i):'Intercept',v])}/></>}
      {!!run.checkpoints?.length && names && <details><summary>Inspect directions and curvature</summary><Curvature key={source+method} fit={run} features={names}/></details>}
    </>}
  </>
}
