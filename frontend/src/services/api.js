import {useEffect, useState} from 'react'

export async function api(path, body) {
  const res = await fetch('/api/'+path, body && {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)})
  const data = await res.json().catch(()=>null)
  if (!res.ok) throw Error(data?.detail || 'Request failed ('+res.status+')')
  if (!data || typeof data!=='object') throw Error('Invalid API response')
  return data
}

export function useData(path) {
  const [state,set] = useState({})
  useEffect(()=>{
    let live = true
    if(path) api(path).then(data=>live && set({path,data})).catch(e=>live && set({path,error:e.message}))
    return ()=>{live=false}
  },[path])
  return state.path===path ? state : {}
}
