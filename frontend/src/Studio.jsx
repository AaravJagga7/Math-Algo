import {useCallback,useEffect,useState} from 'react'
import {api,useData,Refresh} from './services/api.js'
import Dashboard from './pages/Dashboard.jsx'
import './styles.css'
import './styles/studio.css'

const pages = ['Overview','Prediction','Dataset','Optimization','Model Evaluation']
const slug = label => label.toLowerCase().replaceAll(' ','-')
function currentPage(){
  return pages.find(page=>'#'+slug(page)===location.hash)||pages[0]
}
const KEYS = ['EDA',...Array.from({length:12},(_,i)=>'E'+String(i+1).padStart(2,'0'))]
const UNKNOWN = Object.fromEntries(KEYS.map(key=>[key,'Unavailable']))

export default function Studio(){
  const health=useData('health')
  const [states,setStates]=useState(null)
  const [page,set]=useState(currentPage)
  // Rereads which results exist. Results written while the app is open appear without a restart.
  const refresh=useCallback(()=>api('experiments').then(setStates).catch(()=>setStates(previous=>previous||UNKNOWN)),[])
  useEffect(()=>{refresh()},[page,refresh])
  useEffect(()=>{
    const navigate=()=>{
      set(currentPage())
      window.scrollTo({top:0,behavior:'instant'})
      document.querySelector('nav a[href="'+('#'+slug(currentPage()))+'"]')?.scrollIntoView({inline:'nearest',block:'nearest'})
    }
    addEventListener('hashchange',navigate)
    return ()=>removeEventListener('hashchange',navigate)
  },[])
  return <Refresh.Provider value={refresh}><div className="studio">
    <nav aria-label="Sections"><span className="mark">Curvance</span>
      {pages.map(p=><a key={p} href={'#'+slug(p)} aria-current={page===p?'page':undefined}>{p}</a>)}
    </nav>
    <header><h1>{page==='Overview'?<>Predicting diabetes with<br/>Newton’s method</>:page}</h1></header>
    {health.error?<main role="alert">Unable to connect. Try again. <button onClick={health.retry}>Retry</button></main>:
      !health.data||!states?<main role="status">Loading…</main>:
      <Dashboard key={page} page={page} health={health.data} states={states}/>}
    <footer>Academic demonstration. Not a medical diagnosis.</footer>
  </div></Refresh.Provider>
}
