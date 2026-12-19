import {useState} from 'react'
import {useData} from '../services/api.js'
import {Bars,Chart,Fields,Matrix,fmt} from '../components/Results.jsx'

export default function Data({schema,state}){
  const [scope,change]=useState('development'),[j,pick]=useState(0),[kind,set]=useState('pearson')
  const {data,error}=useData(state==='Available'?'views/EDA':null)
  const block=data?.[scope], feature=block?.features[j]
  const names=schema.map(f=>f.key)
  return <>
    <label>Population<select value={scope} onChange={e=>change(e.target.value)}>
      <option value="development">Development · training partition</option>
      <option value="full">Full dataset · descriptive only</option>
    </select></label>
    {block?<><Fields data={{rows:block.rows,negative:block.classes[0],positive:block.classes[1],repeated_rows:block.repeated_rows,
      duplicate_groups:block.duplicate_groups,repeated_inputs:block.repeated_inputs,rank:block.rank}}/>
      <Bars title="Missing measurements (%)" entries={block.features.map(f=>[f.name,f.percent])}/>
      <label>Measurement<select value={j} onChange={e=>pick(+e.target.value)}>{schema.map((f,i)=><option key={f.key} value={i}>{f.name} · {f.unit}</option>)}</select></label>
      <Fields data={{missing:feature.missing,...feature.stats,VIF:block.vif[j]}}/>
      <Chart title="Frequency by outcome" x={feature.name+' · bin midpoint ('+schema[j].unit+')'} y="Records"
        series={feature.groups.map((g,c)=>({name:'Outcome '+c,points:g.counts.map((v,k)=>[(feature.edges[k]+feature.edges[k+1])/2,v])}))}/>
      {feature.groups.map((g,i)=><details key={i}><summary>Outcome {i} · {g.stats.n} observed · median {fmt(g.stats.median)}</summary><Fields data={g.stats}/></details>)}
      <h2>Feature relationships</h2>
      <label>Statistic<select value={kind} onChange={e=>set(e.target.value)}>
        {['pearson','spearman','covariance','pairs','comissing'].map(k=><option key={k}>{k}</option>)}</select></label>
      <Matrix key={kind} title={kind} values={kind==='comissing'?block.comissing:block.matrices[kind]} labels={kind==='comissing'?names:[...names,'Outcome']}/>
      <Bars title="Pearson association with outcome" entries={names.map((n,k)=>[n,block.matrices.pearson[k][8]])}/>
      <p>Pairwise observed values for associations. VIF uses within-population medians. Undefined VIF can indicate a constant or redundant column. Duplicate records remain included.</p>
    </>:<p role="status">EDA · {error || (state==='Available'?'Loading…':state)} · python -m scripts.research EDA</p>}
    <h2>Source schema · full dataset</h2>
    {schema.map(f=><article key={f.key}><b>{f.name} ({f.unit})</b><span>{f.optional?'Zero means missing':'Zero retained'} · {f.missing} missing</span></article>)}
  </>
}
