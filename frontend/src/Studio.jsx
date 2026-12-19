import {useEffect, useState} from 'react'
import {useData} from './services/api.js'
import Dashboard from './pages/Dashboard.jsx'
import './styles.css'
import './styles/studio.css'

const pages = ['Overview','Prediction','Dataset','Optimization','Model Evaluation']
const slug = label => label.toLowerCase().replaceAll(' ','-')
function currentPage(){
  return pages.find(page=>'#'+slug(page)===location.hash)||pages[0]
}

export default function Studio(){
  const health=useData('health'), index=useData('experiments')
  const [page,set]=useState(currentPage)
  useEffect(()=>{
    const navigate=()=>{
      set(currentPage())
      window.scrollTo({top:0,behavior:'instant'})
      document.querySelector('nav a[href="'+('#'+slug(currentPage()))+'"]')?.scrollIntoView({inline:'nearest',block:'nearest'})
    }
    addEventListener('hashchange',navigate)
    return ()=>removeEventListener('hashchange',navigate)
  },[])
  const error=health.error||index.error
  return <div className="studio">
    <nav aria-label="Sections"><span className="mark">Curvance</span>
      {pages.map(p=><a key={p} href={'#'+slug(p)} aria-current={page===p?'page':undefined}>{p}</a>)}
    </nav>
    <header><h1>{page==='Overview'?<>Predicting diabetes with<br/>Newton’s method</>:page}</h1></header>
    {error?<main role="alert">Unable to reach the scientific service. <button onClick={()=>location.reload()}>Retry</button></main>:
      !health.data||!index.data?<main role="status">Loading model and data…</main>:
      <Dashboard key={page} page={page} health={health.data} states={index.data}/>}
    <footer>Academic demonstration only. No clinical diagnosis.</footer>
  </div>
}
