import {useContext,useState} from 'react'
import {segments} from '../services/research.js'
import {Refresh,notice} from '../services/api.js'
import {field,status} from '../services/labels.js'

export const fmt = x => x == null ? 'Undefined' : typeof x === 'number' ? Number(x.toPrecision(5)).toString() : String(x)
const colors=['#6ea8ff','#ff8a4c','#b7a6ff','#f4c46d','#78d7cd','#db91c3','#fff','#a8a8a8']

export const percent = (x, digits = 1) => Number.isFinite(x) ? (100*x).toFixed(digits)+'%' : '—'

export function Fields({data={}}) {
  return <dl>{Object.entries(data).filter(([,v])=>v===null || typeof v!=='object').map(([k,v])=>
    <div key={k}><dt>{field(k)}</dt><dd>{k==='status'?status(v):fmt(v)}</dd></div>)}</dl>
}

/** Scores with an explicit display kind: share of records or a plain decimal. */
export function Scores({items}) {
  return <dl>{items.map(([label,value,kind='plain',note])=>
    <div key={label}><dt>{label}</dt><dd>{value==null?'—':kind==='percent'?percent(value):fmt(value)}</dd>
      {note&&<small>{note}</small>}</div>)}</dl>
}

/** Actual classes in rows, predicted classes in columns. */
export function Confusion({tn,fp,fn,tp}) {
  const cell=(label,count,tone)=><td className={tone}><small>{label}</small><b>{count}</b></td>
  return <div className="confusion" role="region" aria-label="Confusion matrix">
    <table><thead><tr><td/><th scope="col">Predicted negative</th><th scope="col">Predicted positive</th></tr></thead>
      <tbody>
        <tr><th scope="row">Actual negative</th>{cell('True negative',tn,'good')}{cell('False positive',fp,'bad')}</tr>
        <tr><th scope="row">Actual positive</th>{cell('False negative',fn,'bad')}{cell('True positive',tp,'good')}</tr>
      </tbody></table>
  </div>
}

/** One short sentence for an unavailable request, with a retry that rereads what exists. */
export function Notice({request,state,what='Results'}) {
  const refresh=useContext(Refresh)
  const text=notice(request,state,what)
  const waiting=text==='Loading…'
  return <p role="status" className="notice">{text}
    {!waiting&&<button type="button" onClick={()=>{request?.retry?.();refresh()}}>Retry</button>}</p>
}

export function Comparison({title,headers,rows}) {
  return <div className="comparison" tabIndex="0" role="region" aria-label={title}>
    <table><caption>{title}</caption>
      <thead><tr>{headers.map(h=><th scope="col" key={h}>{h}</th>)}</tr></thead>
      <tbody>{rows.map(([label,...cells],i)=><tr key={i}>
        <th scope="row">{label}</th>{cells.map((v,j)=><td key={j}>{v==null?'—':fmt(v)}</td>)}
      </tr>)}</tbody>
    </table>
  </div>
}

export function Bars({title,entries,signed:forceSigned=false}) {
  const max=Math.max(...entries.map(([,v])=>Number.isFinite(v)?Math.abs(v):0))||1
  const signed=forceSigned||entries.some(([,v])=>Number.isFinite(v)&&v<0)
  return <figure><figcaption>{title}</figcaption>{entries.map(([label,v],i)=>{
    if(!Number.isFinite(v)) return <div className="bar" key={i}><span>{label}</span><span/><output>{v??'Unavailable'}</output></div>
    const w=Math.abs(v)/max*(signed?50:100)
    return <div className="bar" key={i}><span>{label}</span><div className="track">
      <div style={{marginLeft:(signed?50-(v<0?w:0):0)+'%',width:w+'%',background:signed&&v>0?colors[1]:colors[0]}}/>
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
          onClick={()=>set([i,j])} style={{background:v==null?'var(--line)':v<0?'var(--blue)':'var(--red)',opacity:v==null?1:.12+.88*Math.abs(v)/max}}/>
      }))}</div>
    <p>{labels?.[r]??r} × {cols?.[c]??c}　<b>{fmt(values[r]?.[c])}</b></p>
    <small>Row and column order · {labels?.join(' · ')}<br/>Orange positive · blue negative · intensity shows magnitude</small>
  </figure>
}

export function Chart({title,x,y,series}) {
  const [cursor,seek]=useState(0)
  const lines=series.map((s,i)=>{
    const parts=segments(s.points)
    return {...s,parts,points:parts.flat(),color:colors[(s.colorIndex??i)%colors.length]}
  }).filter(s=>s.points.length)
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
      {lines.map(({parts,name,color,style})=>parts.map((points,j)=>{
        const stride=Math.max(1,Math.ceil(points.length/900))
        return <g key={name+j}>
          {style!=='scatter' && <polyline fill="none" stroke={color} strokeWidth="2.4" strokeDasharray={style==='fit'?'7 4':undefined}
            points={points.filter((_,k)=>!(k%stride)||k===points.length-1).map(([a,b])=>X(a)+','+Y(b)).join(' ')}/>}
          {style!=='fit' && (points.length<45||style==='scatter') && points.map(([a,b],k)=><circle key={k} cx={X(a)} cy={Y(b)} r="4" fill={color}><title>{name} · {fmt(a)}, {fmt(b)}</title></circle>)}</g>
      }))}
      <line x1={X(target)} x2={X(target)} y1="29" y2="218" stroke="currentColor" strokeDasharray="4 4"/>
    </svg>
    <input type="range" aria-label={'Inspect '+title} min="0" max="1000" value={cursor} onChange={e=>seek(+e.target.value)}/>
    <div className="legend">{lines.filter(s=>s.style!=='fit').map(({name,points,color})=>{
      const [a,b]=points.reduce((p,q)=>Math.abs(p[0]-target)<=Math.abs(q[0]-target)?p:q)
      return <span key={name} style={{borderLeft:'4px solid '+color}}>{name} · {fmt(a)}, {fmt(b)}</span>
    })}</div>
  </figure>
}
