import {useState} from 'react'
import {Bars,Comparison,Fields,Notice,Scores,fmt,percent} from '../components/Results.jsx'
import Valley from '../components/ReferenceValley.jsx'
import {useData,available} from '../services/api.js'
import {family,term} from '../services/labels.js'
import {convergenceSummary} from '../services/research.js'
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

function Overview({health,states,selected}){
  const m=selected.data
  const benchmark=useData(available(states.E01)?'views/E01':null)
  const held=useData(available(states.E12)?'evaluation':null)
  const requests=[selected,benchmark,held]
  const runs=benchmark.data?.cases[0].runs
  const e=held.data
  const stats=[['Records',health.rows],['Input measurements',health.schema.length]]
  if(m) stats.push(['Fitted parameters',m.model.beta.length])
  if(e) stats.push(['Reserved accuracy',percent(e.accuracy)],['Reserved ROC-AUC',fmt(e.auc)])
  const absent=requests.every(r=>!r.data&&!r.loading)
  const partial=!absent&&requests.some(r=>!r.data&&!r.loading)
  return <>
    <Valley/>
    <dl className="results">{stats.map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    <main>
      <div className="split"><div>
        <h2>Dataset</h2>
        <p>The Pima Indians Diabetes dataset records {health.schema.length} measurements for {health.rows} women of Pima heritage aged 21 and older. Results may not generalize to other populations.</p>
        <a href="#dataset">Explore measurements →</a>
      </div><div>
        <h2>Fitted model</h2>
        {m?<>
          <p>{family(m.model.name)} · {m.model.beta.length} parameters including the intercept · λ = {fmt(m.model.lam)}</p>
          <p>Damped Newton reached the stopping tolerance in {m.fit.final.iteration} accepted steps · final objective {fmt(m.fit.final.loss)}</p>
        </>:selected.loading?<p role="status">Loading…</p>:null}
        {e&&<Scores items={[['Balanced accuracy',e.balanced_accuracy,'percent'],['F1',e.f1],['Log loss',e.log_loss]]}/>}
      </div></div>
      {absent&&<Notice request={selected} state={states.E08} what="Results"/>}
      {partial&&<Notice request={requests.find(r=>!r.data&&!r.loading)} state={states.E08} what="Some results"/>}
      {runs&&<>
        <h2>Optimizer comparison</h2>
        {convergenceSummary(runs)&&<p>{convergenceSummary(runs)}</p>}
        <Stationarity runs={runs}/>
        <p><a href="#optimization">Inspect optimizer trajectories →</a></p>
      </>}
    </main>
  </>
}

// Development-only comparison of feature families. Reserved data never enters this view.
function Selection({selected,state}){
  const m=selected.data
  if(!m) return <Notice request={selected} state={state} what="Model"/>
  const best=[...new Set(m.search.map(c=>c.name))].map(n=>[family(n),
    m.search.filter(c=>c.name===n&&c.status==='converged').sort((a,b)=>a.log_loss-b.log_loss)[0]?.log_loss])
  return <>
    <h2>Development comparison</h2>
    <p>Five-fold cross-validation on the development partition. The lowest pooled log loss decides; within 0.0001, the family with fewer terms is preferred.</p>
    <div className="split">
      <Bars title="Best cross-validated log loss by family" entries={best}/>
      <Bars signed title={family(m.model.name)+' · coefficients per '+(m.model.name==='M0'?'original unit':'training standard deviation')}
        entries={m.model.features.map((n,i)=>[term(n),m.model.beta[i+1]])}/>
    </div>
    <Comparison title="Cross-validation by family and penalty · parameter counts include the intercept"
      headers={['Family','λ','Parameters','Log loss','ROC-AUC','Accuracy','Median κ₂(H)','Fit']}
      rows={m.search.map(c=>[family(c.name)+(c.name===m.model.name&&c.lam===m.model.lam?' · selected':''),c.lam,c.parameters,c.log_loss,c.auc,
        c.accuracy==null?null:percent(c.accuracy),c.median_condition,c.status==='converged'?'Converged':'Failed'])}/>
    <details><summary>Feature definitions</summary>
      {[...new Set(m.search.map(c=>c.name))].map(n=><p key={n}><b>{family(n)}</b> · {m.search.find(c=>c.name===n).features.map(term).join(' · ')}</p>)}
    </details>
  </>
}

function Reserved({state,calibration}){
  const request=useData(available(state)?'views/E12':null)
  return request.data?<Evaluation data={request.data} calibrationOnly={calibration}/>:<Notice request={request} state={state}/>
}

export default function Dashboard({health,states,page}){
  const selected=useData(available(states.E08)?'training':null)
  const m=selected.data
  if(page==='Overview') return <Overview {...{health,states,selected}}/>
  return <main>
    {page==='Prediction'&&<Predict schema={health.schema} available={!!m} request={selected} state={states.E08}/>}
    {page==='Dataset'&&<Tabs names={['Exploration','Feature sets']}>{tab=>tab==='Exploration'?
      <Data schema={health.schema} state={states.EDA}/>:<Selection selected={selected} state={states.E08}/>}</Tabs>}
    {page==='Optimization'&&<Tabs names={['Convergence','Curvature','Computational complexity','Numerical stability']}>{tab=>{
      if(tab==='Convergence') return <Optimization states={states} request={selected} fit={m?.fit} features={m?.model.features}/>
      if(tab==='Curvature') return m?<Curvature fit={m.fit} features={m.model.features} diagnostics={m.curvature} landscape={m.landscape}/>:<Notice request={selected} state={states.E08} what="Model"/>
      return <Research states={states} ids={tab==='Computational complexity'?['E03','E04']:['E05','E06','E07','E10']}/>
    }}</Tabs>}
    {page==='Model Evaluation'&&<Tabs names={['Predictive performance','Model selection','Calibration','Robustness']}>{tab=>{
      if(tab==='Model selection') return <Selection selected={selected} state={states.E08}/>
      if(tab==='Robustness') return <Research states={states} ids={['E09','E11']}/>
      return <Reserved state={states.E12} calibration={tab==='Calibration'}/>
    }}</Tabs>}
  </main>
}
