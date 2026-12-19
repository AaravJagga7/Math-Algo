import {useEffect, useState} from 'react'

export async function api(path, body) {
  const res = await fetch('/api/'+path, body && {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)})
  if (!res.ok) throw Error((await res.json()).detail || 'Request failed')
  return res.json()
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
