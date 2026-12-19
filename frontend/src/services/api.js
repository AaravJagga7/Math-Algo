import {createContext,useCallback,useEffect,useState} from 'react'

// Server wording stays in `detail` for tests and debugging. Screens use notice().
export class ApiError extends Error {
  constructor(kind,status,detail){
    super(detail||kind)
    this.kind=kind
    this.status=status
    this.detail=detail||''
  }
}

export async function api(path, body) {
  let res
  try {
    res = await fetch('/api/'+path, body && {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)})
  } catch {
    throw new ApiError('network',0,'Unable to connect')
  }
  const data = await res.json().catch(()=>null)
  if (!res.ok) {
    const detail = typeof data?.detail==='string' ? data.detail : ''
    const kind = res.status===404 ? 'missing' : res.status===409 ? 'outdated' : res.status===422 ? 'invalid' : res.status>=500 ? 'server' : 'request'
    throw new ApiError(kind,res.status,detail||'Request failed ('+res.status+')')
  }
  if (!data || typeof data!=='object') throw new ApiError('server',res.status,'Invalid API response')
  return data
}

// Each request keeps its own loading, success and error state. retry() repeats it.
export function useData(path, token=0) {
  const [state,set] = useState({})
  const [again,setAgain] = useState(0)
  useEffect(()=>{
    let live = true
    const stamp = {path,token,again}
    if(path) api(path).then(data=>live && set({...stamp,data})).catch(error=>live && set({...stamp,error}))
    return ()=>{live=false}
  },[path,token,again])
  const retry = useCallback(()=>setAgain(n=>n+1),[])
  const current = state.path===path && state.token===token && state.again===again
  return {data:current?state.data:undefined, error:current?state.error:undefined, loading:!!path&&!current, retry}
}

// Studio provides a function that rereads which results currently exist.
export const Refresh = createContext(()=>{})

export const available=state=>['Available','Contains failures'].includes(state)

const reason=(text,what)=>/stale|incompatible|out of date/i.test(text) ? what+' out of date.' : what+' unavailable.'

/** One short sentence for an unavailable request. Never repeats server wording. */
export function notice(request,state,what='Results'){
  const error=request?.error
  if(error){
    if(error.kind==='network'||error.kind==='server'||error.kind==='request') return 'Unable to connect. Try again.'
    return reason(error.detail||'',what)
  }
  if(request?.loading) return 'Loading…'
  if(available(state)) return 'Loading…'
  return reason(state||'',what)
}
