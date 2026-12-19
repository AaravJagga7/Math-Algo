import {useState} from 'react'
import {Bars, Chart, Fields, fmt} from '../components/Results.jsx'
import {useData} from '../services/api.js'
import {Convergence} from './Optimization.jsx'
import Evaluation from './Evaluation.jsx'

const titles=['Shared benchmark','Stabilization','Dimension scaling','Sample scaling','Separation','Collinearity','Difference steps','Model selection','Regularization','Initialization','Missing measurements','Calibration']
const available=s=>['Available','Contains failures'].includes(s)

export function ModelPaths({data}){
  const rows=data.filter(r=>r.fit.status==='converged')
  const names=rows[0]?.preprocessing?.features
  return <>{names && <Chart title="M1 coefficient paths" x="Penalty λ" y="Standardized coefficient"
    series={names.map((name,j)=>({name,points:rows.map(r=>[r.cv.lam,r.fit.beta[j+1]])}))}/>}
    <Bars title="Development log loss · converged candidates" entries={data.filter(r=>r.cv.status==='converged').map(r=>[r.cv.name+' · '+r.cv.impute+' · λ '+r.cv.lam,r.cv.log_loss])}/>
    {data.map(({cv,fit,norm,curvature,sensitivity},i)=><details key={i}>
      <summary>{cv.name} · {cv.impute} · λ {cv.lam} · fit {fit.status} · CV {cv.status}</summary>
      <p>{cv.features?.join(' · ')}</p><Fields data={cv}/><Fields data={{coefficient_norm:norm,condition:curvature?.condition??null}}/>
      {sensitivity&&<Fields data={sensitivity}/>}</details>)}</>
}

function Benchmark({id,data}){
  const [index,pick]=useState(0), [metric,measure]=useState('seconds')
  const {cases,scaling}=data, current=cases[index]
  const scale=['E03','E04'].includes(id)
  const axis=id==='E03'?'d':'n'
  const methods=cases[0].runs.map(r=>r.method)
  const label=c=>({
    E03:'d '+c.d,E04:'n '+c.n,E05:c.mode+' λ '+c.lam,E06:'ρ '+c.rho,
    E07:'h '+c.h,E10:(c.start==='zero'?'Zero':'Seeded')+' · GD '+c.rate
  }[id]||id)
  return <>
    {['E01','E02'].includes(id) && <Convergence runs={current.runs}/>}
    {scale && <><label>Time measure<select value={metric} onChange={e=>measure(e.target.value)}>
      <option value="seconds">Total</option><option value="per_step">Per accepted step</option></select></label>
      <Chart title="Empirical scaling · successful samples only" x={'log₁₀ '+(axis==='d'?'features':'rows')} y="log₁₀ median seconds"
        series={methods.map(name=>({name,points:cases.map(c=>{
          const r=c.runs.find(r=>r.method===name)
          return [Math.log10(c[axis]),r?.status==='converged'?Math.log10(r.timing?.[metric]?.median):NaN]
        })}))}/>
      {scaling.filter(r=>r.metric===metric).map(r=><Fields key={r.method} data={r}/>)}
      <p>Per-step reference for n rows and p parameters · GD O(np), dense Newton and FD O(np² + p³). Including the design, GD uses O(np + p) storage and dense methods O(np + p²). Traced step peaks exclude the design and may omit native workspaces.</p></>}
    {['E05','E06','E07','E10'].includes(id) && <Bars title={({E05:'Final coefficient norm',E06:'Hessian condition',E07:'Relative Hessian error',E10:'Accepted iterations'})[id]}
      entries={cases.flatMap(c=>c.runs.map(r=>[label(c)+' · '+r.method+' · '+r.status,({E05:r.norm,E06:r.curvature.condition,E07:r.curvature.fd_relative,E10:r.final?.iteration})[id]]))}/>}
    {cases.length>1 && <label>Inspect case<select value={index} onChange={e=>pick(+e.target.value)}>
      {cases.map((c,i)=><option key={i} value={i}>{label(c)}</option>)}</select></label>}
    <Fields data={current}/>
    {id==='E05' && ['loss','norm'].map(k=><Chart key={k} title={k==='loss'?'Separation · loss':'Separation · coefficient growth'}
      x="Accepted iterations" y={k==='loss'?'Penalized mean loss':'Coefficient L2 norm'}
      series={current.runs.map(r=>({name:r.method,points:r.trajectory.map(t=>[t.iteration,t[k]])}))}/>)}
    {current.runs.map(r=><details key={r.method}><summary>{r.method} · {r.status} · {fmt(r.final?.iteration)} steps · {fmt(r.timing?.seconds?.median)} s median</summary>
      <Fields data={{failure:r.failure||'—',norm:r.norm,traced_step_bytes:r.traced_step_peak_bytes,...r.final}}/>
      {r.timing&&<><h2>Successful total time (s)</h2><Fields data={{...r.timing,...r.timing.seconds}}/><h2>Time per accepted step (s)</h2><Fields data={r.timing.per_step||{}}/></>}
      <h2>Evaluation counts</h2><Fields data={r.counts}/><Fields data={r.curvature}/>
      {r.validation&&<><h2>Development validation</h2><Fields data={r.validation}/></>}</details>)}
  </>
}

export default function Research({states}){
  const [id,pick]=useState('E01')
  const {data,error}=useData(available(states[id])?'views/'+id:null)
  return <><label>Investigation<select value={id} onChange={e=>pick(e.target.value)}>
    {titles.map((t,i)=>{
      const k='E'+String(i+1).padStart(2,'0')
      return <option key={k} value={k}>{k} · {t} · {states[k]}</option>
    })}</select></label>
    {!data?<p role="status">{error || (available(states[id])?'Loading…':states[id])} · python -m scripts.research {id}</p>:
      id==='E12'?<Evaluation data={data}/>:id==='E08'?<><Fields data={data.model}/><p>{data.selection}</p>
        <Bars title="Development log loss" entries={data.search.map(c=>[c.name+' λ '+c.lam+' '+c.status,c.log_loss])}/></>:
      ['E09','E11'].includes(id)?<ModelPaths data={data}/>:<Benchmark key={id} id={id} data={data}/>}
    </>
}
