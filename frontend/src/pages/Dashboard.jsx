import {useState} from 'react'
import {Fields,Bars,Comparison,fmt} from '../components/Results.jsx'
import Valley from '../components/ReferenceValley.jsx'
import {useData,available,message} from '../services/api.js'
import Predict from './Prediction.jsx'
import Optimization,{Curvature,Stationarity} from './Optimization.jsx'
import Data from './Data.jsx'
import Evaluation from './Evaluation.jsx'
import Research from './Research.jsx'

function Tabs({names,children}){
  const [active,pick]=useState(names[0])
  return <>
    <div className="row tabs" role="group" aria-label="Views">
      {names.map(name=><button key={name} aria-pressed={active===name} onClick={()=>pick(name)}>{name}</button>)}
    </div>
    <div key={active}>{children(active)}</div>
  </>
}

function Overview({health,states,m,status}){
  const benchmark=useData(available(states.E01)?'views/E01':null)
  const held=useData(available(states.E12)?'evaluation':null)
  const items=[
    ['Records',health.rows],['Original inputs',health.schema.length],
    ['Fitted parameters',m?.model.beta.length??'Unavailable'],
    ['Holdout accuracy',held.data?(100*held.data.accuracy).toFixed(1)+'%':'Unavailable']
  ]
  return <>
    <Valley/>
    <dl className="results">{items.map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    <main>
      <div className="split"><div>
        <h2>Dataset</h2>
        <p>The Pima Indians Diabetes dataset covers women of Pima heritage aged 21 and older. Results may not generalize to other populations.</p>
        <a href="#dataset">Explore measurements →</a>
      </div><div>
        <h2>Fitted model</h2>
        {m?<p>{m.model.name} · Damped Newton · {m.fit.final.iteration} accepted steps · final objective {fmt(m.fit.final.loss)}</p>:<p>{status}</p>}
        {held.data?<Fields data={{'ROC-AUC':held.data.auc,'Log loss':held.data.log_loss,'F1':held.data.f1}}/>:<p>Reserved evaluation · {message(held,states.E12)}</p>}
      </div></div>
      <h2>Recorded comparison</h2>
      {benchmark.data?<Stationarity runs={benchmark.data.cases[0].runs}/>:<p>{message(benchmark,states.E01)}</p>}
      <p><a href="#optimization">Inspect optimizer trajectories →</a></p>
    </main>
  </>
}

function Selection({m,status}){
  if(!m) return <p role="status">{status}</p>
  return <>
    <h2>Development comparison</h2>
    <p>Five-fold validation · lowest pooled log loss. Within 0.0001, prefer fewer terms, then earlier family and lower loss.</p>
    <div className="split">
      <Bars title="Best valid log loss by family" entries={[...new Set(m.search.map(c=>c.name))].map(n=>[n,m.search.filter(c=>c.name===n&&c.status==='converged').sort((a,b)=>a.log_loss-b.log_loss)[0]?.log_loss])}/>
      <Bars signed title={m.model.name+' · coefficients per '+(m.model.name==='M0'?'original unit':'training standard deviation')} entries={m.model.features.map((n,i)=>[n,m.model.beta[i+1]])}/>
    </div>
    <Comparison title="Training folds only · parameter counts include the intercept" headers={['Family','λ','Parameters','Log loss','ROC-AUC','Accuracy','Median κ₂(H)','Status']}
      rows={m.search.map(c=>[c.name+(c.name===m.model.name&&c.lam===m.model.lam?' · selected':''),c.lam,c.parameters,c.log_loss,c.auc,c.accuracy,c.median_condition,c.status])}/>
    <details><summary>Feature definitions</summary>{m.search.filter(c=>c.lam===.01).map(c=><p key={c.name}>{c.name} · {c.features.join(' · ')}</p>)}</details>
  </>
}

function Reserved({state,calibration}){
  const request=useData(available(state)?'views/E12':null)
  return request.data?<Evaluation data={request.data} calibrationOnly={calibration}/>:<p role="status">{message(request,state)}</p>
}

export default function Dashboard({health,states,page}){
  const selected=useData(available(states.E08)?'training':null)
  const m=selected.data,status=message(selected,states.E08)
  if(page==='Overview') return <Overview {...{health,states,m,status}}/>
  return <main>
    {page==='Prediction'&&<Predict schema={health.schema} available={!!m} status={status} model={m?.model}/>}
    {page==='Dataset'&&<Tabs names={['Exploration','Feature engineering']}>{tab=>tab==='Exploration'?
      <Data schema={health.schema} state={states.EDA}/>:<Selection {...{m,status}}/>}</Tabs>}
    {page==='Optimization'&&<Tabs names={['Convergence','Curvature','Computational complexity','Numerical stability']}>{tab=>{
      if(tab==='Convergence') return <Optimization states={states} status={status} fit={m?.fit} features={m?.model.features}/>
      if(tab==='Curvature') return m?<Curvature fit={m.fit} features={m.model.features} diagnostics={m.curvature} landscape={m.landscape}/>:<p>{status}</p>
      return <Research states={states} ids={tab==='Computational complexity'?['E03','E04']:['E05','E06','E07','E09','E10']}/>
    }}</Tabs>}
    {page==='Model Evaluation'&&<Tabs names={['Predictive performance','Model selection','Calibration','Robustness']}>{tab=>{
      if(tab==='Model selection') return <Selection {...{m,status}}/>
      if(tab==='Robustness') return <Research states={states} ids={['E11','E09']}/>
      return <Reserved state={states.E12} calibration={tab==='Calibration'}/>
    }}</Tabs>}
  </main>
}
