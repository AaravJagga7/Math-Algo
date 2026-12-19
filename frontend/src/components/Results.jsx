import {useState} from 'react'

export const fmt = x => x == null ? 'Undefined' : typeof x === 'number' ? Number(x.toPrecision(6)).toString() : String(x)

export function Fields({data}) {
  return <dl>{Object.entries(data).filter(([,v])=>v===null || typeof v!=='object').map(([k,v])=>
    <div key={k}><dt>{k.replaceAll('_',' ')}</dt><dd>{fmt(v)}</dd></div>)}</dl>
}

export function Raw({data,title='Inspect raw values'}) {
  const [open,set] = useState(false)
  return <details onToggle={e=>set(e.currentTarget.open)}><summary>{title}</summary>{open && <pre>{JSON.stringify(data,null,2)}</pre>}</details>
}

export function Matrix({values}) {
  const max = Math.max(...values.flat().map(Math.abs)) || 1
  return <div className="matrix" style={{gridTemplateColumns:'repeat('+values.length+',1fr)'}}>{values.flat().map((v,i)=>
    <span key={i} title={String(v)} style={{background:v<0?'#e69562':'#20ab97',opacity:.08+.92*Math.abs(v)/max}}/>)}</div>
}
