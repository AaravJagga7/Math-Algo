import {useState} from 'react'
import {Bars, Chart, Fields, Notice, fmt, Comparison, percent} from '../components/Results.jsx'
import {useData,available} from '../services/api.js'
import {Convergence,Stationarity} from './Optimization.jsx'
import {coefficient,featureNames,penaltyPaths,scalingSeries,methodName,theory} from '../services/research.js'
import {status as statusLabel,term,variant} from '../services/labels.js'

const titles=['Shared benchmark','Stabilization','Dimension scaling','Sample scaling','Separation','Collinearity','Finite-difference accuracy','Model selection','Regularization','Initialization & learning rate','Missing measurements','Calibration']

function Ablations({data}){
  const names=featureNames(data)
  const [feature,choose]=useState(names[0])
  return <>
    <label>Compare a fitted term · fixed λ {data[0].cv.lam}
      <select value={feature} onChange={event=>choose(event.target.value)}>
        {names.map(name=><option key={name} value={name}>{term(name)}</option>)}
      </select>
    </label>
    <Bars title={'Coefficient per standard deviation · '+term(feature)} entries={data.map(row=>[
      variant(row.cv),coefficient(row,feature)
    ])}/>
    <p>Each coefficient uses its own training standard deviation. Excluded means the term was absent from that model.</p>
  </>
}

export function ModelPaths({data,experiment='E09'}){
  const paths=penaltyPaths(data).map(s=>({...s,name:term(s.name)}))
  return <>{experiment==='E11'?<Ablations data={data}/>:<Chart title="Regularization coefficient paths · linear standardized model" x="Penalty λ" y="Standardized coefficient" series={paths}/>}
    <Bars title="Development log loss" entries={data.map(r=>[variant(r.cv)+' · λ '+r.cv.lam,r.cv.status==='converged'?r.cv.log_loss:statusLabel(r.cv.status)])}/>
    {data.map(({cv,fit,norm,curvature,sensitivity},i)=><details key={i}>
      <summary>{variant(cv)} · λ {cv.lam} · fit {statusLabel(fit.status)} · CV {statusLabel(cv.status)}</summary>
      <p>{cv.features?.map(term).join(' · ')}</p>
      <Fields data={{parameters:cv.parameters,cv_auc:cv.auc,cv_accuracy:cv.accuracy!=null?percent(cv.accuracy):null,
        coefficient_norm:norm,condition:curvature?.condition??null}}/>
      {sensitivity&&<Bars title="Probability change per unit at development medians" entries={Object.entries(sensitivity).filter(([key,v])=>v!=null && cv.features.includes(key)).map(([k,v])=>[term(k),v])}/>}</details>)}</>
}

function Benchmark({id,data}){
  const [index,pick]=useState(0), [metric,measure]=useState('seconds')
  const {cases,scaling}=data, current=cases[index]
  const scale=['E03','E04'].includes(id)
  const axis=id==='E03'?'d':'n'
  const fits=scaling.filter(r=>r.metric===metric)
  const label=c=>({
    E03:'d = '+c.d,E04:'n = '+c.n,E05:c.mode+' · λ '+c.lam,E06:'ρ = '+c.rho,
    E07:'h = '+c.h,E10:(c.start==='zero'?'Zero':'Seeded')+' · GD '+c.rate
  }[id]||id)
  return <>
    {['E01','E02'].includes(id) && <Convergence runs={current.runs}/>}
    {scale && <><label>Time measure<select value={metric} onChange={e=>measure(e.target.value)}>
      <option value="seconds">Total</option><option value="per_step">Per accepted step</option></select></label>
      <Chart title="Timing medians · dashed least-squares fits" x={'log₁₀ '+(axis==='d'?'features d':'rows n')} y={metric==='seconds'?'log₁₀ total seconds':'log₁₀ seconds per accepted step'}
        series={scalingSeries(cases,scaling,axis,metric)}/>
      <Comparison title="log₁₀ time = intercept + exponent × log₁₀ size"
        headers={['Optimizer','Theoretical step','Fit','Sizes','Valid samples','Failed samples','Intercept','Exponent','R²']}
        rows={fits.map(f=>[methodName(f.method),theory[f.method],f.status,f.valid_sizes,f.measurements,f.failed_samples,f.intercept,f.slope,f.r_squared])}/>
      <small>At least five valid sizes are required. R² is undefined for constant timings. Each size contributes one median.</small>
      <Comparison title="Successful timing samples and interquartile range (seconds)"
        headers={[axis,'Method','Trace status','Valid','Failed','Q1','Median','Q3']}
        rows={cases.flatMap(c=>c.runs.map(r=>{
          const t=r.timing[metric]
          return [c[axis],methodName(r.method),statusLabel(r.status),t?.count??0,r.timing.failures,t?.q1,t?.median,t?.q3]
        }))}/>
      <p>With p = d + 1 including the intercept, one GD step costs O(np), dense Newton and FD O(np² + p³). Total time also depends on iteration count. The fitted exponent describes only the measured range.</p>
      <small>Including the design, GD storage is O(np + p) and dense storage O(np + p²). Traced peaks exclude the design and may omit native workspaces.</small></>}
    {['E05','E06','E07','E10'].includes(id) && <Bars title={({E05:'Final coefficient norm',E06:'Hessian condition',E07:'Relative Hessian error',E10:'Accepted iterations'})[id]}
      entries={cases.flatMap(c=>c.runs.map(r=>[label(c)+' · '+methodName(r.method)+' · '+statusLabel(r.status),({E05:r.norm,E06:r.curvature.condition,E07:r.curvature.fd_relative,E10:r.final?.iteration})[id]]))}/>}
    {cases.length>1 && <label>Inspect case<select value={index} onChange={e=>pick(+e.target.value)}>
      {cases.map((c,i)=><option key={i} value={i}>{label(c)}</option>)}</select></label>}
    <p>n = {current.n} · d = {current.d} · λ = {current.lam}
      {current.runs.some(r=>r.method==='fd') && ' · FD relative step '+current.h}
      {current.runs.some(r=>r.method==='gd') && ' · GD rate '+current.rate}</p>
    {!['E01','E02'].includes(id)&&<Stationarity runs={current.runs}/>}
    {id==='E05' && ['loss','norm'].map(k=><Chart key={k} title={k==='loss'?'Separation · loss':'Separation · coefficient growth'}
      x="Accepted iterations" y={k==='loss'?'Penalized mean loss':'Coefficient L2 norm'}
      series={current.runs.map(r=>({name:methodName(r.method),points:r.trajectory.map(t=>[t.iteration,t[k]])}))}/>)}
    {current.runs.map(r=><details key={r.method}><summary>{methodName(r.method)} · {statusLabel(r.status)} · {fmt(r.final?.iteration)} steps · {fmt(r.timing?.seconds?.median)} s median</summary>
      <Fields data={{coefficient_norm:r.norm,traced_step_bytes:r.traced_step_peak_bytes,rank:r.curvature.rank,
        successful_samples:r.timing.successes,failed_samples:r.timing.failures}}/>
      {r.curvature.spectrum&&<Bars title="Final Hessian eigenvalues" entries={r.curvature.spectrum.map((v,i)=>['λ '+(i+1),v])}/>}
      <h2>Evaluation counts</h2><Fields data={r.counts}/>
      {r.validation&&<><h2>Development validation</h2><Fields data={r.validation}/></>}</details>)}
  </>
}

export default function Research({states,ids}){
  const [id,pick]=useState(ids[0])
  const request=useData(available(states[id])?'views/'+id:null)
  const {data}=request
  return <>
    <label className="picker">Investigation<select value={id} onChange={e=>pick(e.target.value)}>
      {ids.map(k=><option key={k} value={k}>{titles[Number(k.slice(1))-1]}</option>)}
    </select></label>
    {!data?<Notice request={request} state={states[id]}/>:
      ['E09','E11'].includes(id)?<ModelPaths key={id} data={data} experiment={id}/>:<Benchmark key={id} id={id} data={data}/>}
  </>
}
