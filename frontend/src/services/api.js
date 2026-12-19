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

export const available=state=>['Available','Contains failures'].includes(state)
export function message(request,state){
  const reason=request.error || state || ''
  if(request.error && !/stale|incompatible|invalid artifact|not run/i.test(reason)) return 'Unable to load results. Please retry.'
  if(/stale/i.test(reason)) return 'These results are out of date.'
  if(/incompatible/i.test(reason)) return 'These results are incompatible with the current model or software.'
  if(/invalid artifact/i.test(reason)) return 'Saved results could not be validated.'
  return available(reason)?'Loading…':'No validated results are available yet.'
}
