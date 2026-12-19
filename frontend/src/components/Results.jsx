import {useState} from 'react'

export const fmt = x => x == null ? 'Undefined' : typeof x === 'number' ? Number(x.toPrecision(5)).toString() : String(x)
const colors=['var(--accent)','#d6792e','#7884dc','#c15b95','#408bcd','#9c9240']

export function Fields({data={}}) {
  return <dl>{Object.entries(data).filter(([,v])=>v===null || typeof v!=='object').map(([k,v])=>
    <div key={k}><dt>{k.replaceAll('_',' ')}</dt><dd>{fmt(v)}</dd></div>)}</dl>
}

export function Raw({data,title='Inspect raw values'}) {
  const [open,set] = useState(false)
  return <details onToggle={e=>set(e.currentTarget.open)}><summary>{title}</summary>{open && <pre>{JSON.stringify(data,null,2)}</pre>}</details>
}

export function Bars({title,entries}) {
  const max=Math.max(...entries.map(([,v])=>Math.abs(v||0)))||1
  const signed=entries.some(([,v])=>v<0)
  return <figure><figcaption>{title}</figcaption>{entries.map(([label,v],i)=>{
    const w=Math.abs(v||0)/max*(signed?50:100)
    return <div className="bar" key={i}><span>{label}</span><div className="track">
      <div style={{marginLeft:(signed?50-(v<0?w:0):0)+'%',width:w+'%',background:v<0?colors[1]:colors[0]}}/>
    </div><output>{fmt(v)}</output></div>
  })}</figure>
}

export function Matrix({values,labels,cols=labels,title='Matrix'}) {
  const [cell,set]=useState([0,0])
  const max=Math.max(...values.flat().map(Math.abs))||1
  const [r,c]=cell
  return <figure><figcaption>{title}</figcaption>
    <div className="matrix" style={{gridTemplateColumns:'repeat('+values[0].length+',1fr)'}}>
      {values.map((row,i)=>row.map((v,j)=>{
        const label=(labels?.[i]??i)+' / '+(cols?.[j]??j)+' = '+fmt(v)
        return <button key={i+'-'+j} aria-label={label} title={label} onFocus={()=>set([i,j])} onPointerEnter={()=>set([i,j])}
          onClick={()=>set([i,j])} style={{background:v==null?'var(--line)':v<0?'#db7b36':'#19aa97',opacity:v==null?1:.12+.88*Math.abs(v)/max}}/>
      }))}</div>
    <p>{labels?.[r]??r} × {cols?.[c]??c}　<b>{fmt(values[r]?.[c])}</b></p>
    <small>Row and column order · {labels?.join(' · ')}<br/>Teal positive · orange negative · intensity shows magnitude</small>
  </figure>
}

export function Chart({title,x,y,series}) {
  const [cursor,seek]=useState(0)
  const lines=series.map(s=>({...s,points:s.points.filter(p=>p.every(Number.isFinite))})).filter(s=>s.points.length)
  if(!lines.length) return <p>{title} · no valid points</p>
  const all=lines.flatMap(s=>s.points)
  const extent=j=>all.reduce(([a,b],p)=>[Math.min(a,p[j]),Math.max(b,p[j])],[Infinity,-Infinity])
  const [xmin,xmax]=extent(0), [ymin,ymax]=extent(1)
  const dx=xmax-xmin||1,dy=ymax-ymin||1
  const X=t=>86+510*(t-xmin)/dx, Y=t=>218-189*(t-ymin)/dy
  const target=xmin+(xmax-xmin)*cursor/1000
  return <figure><figcaption>{title}</figcaption>
    <svg viewBox="0 0 640 278" role="img" aria-label={title+' · '+y+' by '+x}>
      <text x="86" y="16">{y}</text>
      {[0,.25,.5,.75,1].map(t=><g key={t}>
        <line x1="86" x2="596" y1={218-189*t} y2={218-189*t} stroke="var(--line)"/>
        <text x="78" y={223-189*t} textAnchor="end">{fmt(ymin+t*dy)}</text>
        <text x={86+510*t} y="240" textAnchor="middle">{fmt(xmin+t*dx)}</text>
      </g>)}
      <text x="341" y="267" textAnchor="middle">{x}</text>
      {lines.map(({points,name},i)=>{
        const color=colors[i%colors.length]
        const stride=Math.max(1,Math.ceil(points.length/900))
        return <g key={name}><polyline fill="none" stroke={color} strokeWidth="2.6"
          points={points.filter((_,k)=>!(k%stride)||k===points.length-1).map(([a,b])=>X(a)+','+Y(b)).join(' ')}/>
          {points.length<45 && points.map(([a,b],k)=><circle key={k} cx={X(a)} cy={Y(b)} r="4" fill={color}><title>{name} · {fmt(a)}, {fmt(b)}</title></circle>)}</g>
      })}
      <line x1={X(target)} x2={X(target)} y1="29" y2="218" stroke="currentColor" strokeDasharray="4 4"/>
    </svg>
    <input type="range" aria-label={'Inspect '+title} min="0" max="1000" value={cursor} onChange={e=>seek(+e.target.value)}/>
    <div className="legend">{lines.map(({name,points},i)=>{
      const [a,b]=points.reduce((p,q)=>Math.abs(p[0]-target)<=Math.abs(q[0]-target)?p:q)
      return <span key={name} style={{borderLeft:'4px solid '+colors[i%colors.length]}}>{name} · {fmt(a)}, {fmt(b)}</span>
    })}</div>
  </figure>
}
