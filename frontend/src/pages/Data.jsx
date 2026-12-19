import {useState} from 'react'
import {useData,message} from '../services/api.js'
import {unit,name} from '../services/prediction.js'
import {Bars,Chart,Fields,Matrix,fmt} from '../components/Results.jsx'

export default function Data({schema,state}){
  const [scope,change]=useState('development'),[j,pick]=useState(0),[kind,set]=useState('pearson')
  const {data,error}=useData(state==='Available'?'views/EDA':null)
  const block=data?.[scope], feature=block?.features[j]
  const names=schema.map(f=>name(f.key))
  return <>
    <label>Population<select value={scope} onChange={e=>change(e.target.value)}>
      <option value="development">Development · training partition</option>
      <option value="full">Full dataset · descriptive only</option>
    </select></label>
    {block?<><div className="split"><div className="panel"><h3>Outcome distribution</h3><Fields data={{rows:block.rows,negative:block.classes[0],positive:block.classes[1],repeated_rows:block.repeated_rows,
      duplicate_groups:block.duplicate_groups,repeated_inputs:block.repeated_inputs,rank:block.rank}}/>
      <Bars title="Records by outcome" entries={block.classes.map((n,i)=>[i?"Positive":"Negative",n])}/></div>
      <Bars title="Missing measurements · count and percentage" entries={block.features.map(f=>[name(f.name)+" ("+f.missing+")",f.percent])}/></div>
      <label>Measurement<select value={j} onChange={e=>pick(+e.target.value)}>{schema.map((f,i)=><option key={f.key} value={i}>{name(f.key)} · {unit(f)}</option>)}</select></label>
      <Fields data={{missing:feature.missing,...feature.stats,VIF:block.vif[j]}}/>
      <Chart title="Frequency by outcome" x={name(feature.name)+' · midpoint ('+unit(schema[j])+')'} y="Records"
        series={feature.groups.map((g,c)=>({name:'Outcome '+c,points:g.counts.map((v,k)=>[(feature.edges[k]+feature.edges[k+1])/2,v])}))}/>
      {feature.groups.map((g,i)=><details key={i}><summary>Outcome {i} · {g.stats.n} observed · median {fmt(g.stats.median)}</summary><Fields data={g.stats}/></details>)}
      <h2>Feature relationships</h2>
      <label>Statistic<select value={kind} onChange={e=>set(e.target.value)}>
        {['pearson','spearman','covariance','pairs','comissing'].map(k=><option key={k}>{k}</option>)}</select></label>
      <Matrix key={kind} title={kind==='covariance'?'Covariance · product of original units':kind==='pairs'||kind==='comissing'?kind+' · records':kind+' · dimensionless'} values={kind==='comissing'?block.comissing:block.matrices[kind]} labels={kind==='comissing'?names:[...names,'Outcome']}/>
      <Bars title="Pearson association with outcome" entries={names.map((n,k)=>[n,block.matrices.pearson[k][8]])}/>
      <p>Pairwise observed values for associations. VIF uses within-population medians. Undefined VIF can indicate a constant or redundant column. Duplicate records remain included.</p>
    </>:<p role="status">{message({error},state)}</p>}
    <h2>Source schema · full dataset</h2>
    {schema.map(f=><article key={f.key}><b>{name(f.key)} ({unit(f)})</b><span>{f.optional?'Zero means missing':f.key==='pregnancies'?'Zero valid':'Required'} · {f.missing} missing</span></article>)}
  </>
}
