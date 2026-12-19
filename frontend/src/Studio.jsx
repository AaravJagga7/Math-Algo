import {useState} from 'react'
import {useData} from './services/api.js'
import Dashboard from './pages/Dashboard.jsx'
import './styles/studio.css'

const pages = ['Overview','Data intelligence','Prediction studio','Optimization studio','Curvature lab','Model intelligence','Research lab','Results & reproducibility']

export default function Studio(){
  const health=useData('health'), index=useData('experiments')
  const [page,set]=useState(0)
  const [dark,toggle]=useState(false)
  const error=health.error || index.error
  return <div className={dark?'shell dark':'shell'}><aside><strong>◒ Curvance</strong>
    <nav aria-label="Research workspace">{pages.map((p,i)=><button key={p} aria-current={page===i?'page':undefined} onClick={()=>{set(i);window.scrollTo(0,0);document.querySelector('h1').focus()}}>0{i+1}　{p}</button>)}</nav>
    <a href="?lesson">Legacy lesson ↗</a></aside>
    <main><header>AI255TBC　/　UNIT IV<button onClick={()=>toggle(!dark)}>{dark?'Light':'Dark'} mode</button></header>
    <h1 tabIndex="-1">{pages[page]}</h1><p>Academic demonstration only. No clinical diagnosis.</p>
    <div className="readiness" role="status">Curvance model · {health.data?.model_status || (error?'Offline':'Checking…')}</div>
    <section key={page}>{error?<div role="alert">API unavailable · {error} <button onClick={()=>location.reload()}>Retry</button></div>:
      health.data && index.data?<Dashboard page={page} health={health.data} states={index.data}/>:<p role="status">Loading local artifacts…</p>}</section></main></div>
}
