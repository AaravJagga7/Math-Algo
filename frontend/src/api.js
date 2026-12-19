import { useEffect, useState } from 'react'

const getJson = async (url, options) => {
  const r = await fetch(url, options)
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return r.json()
}

/** Predictions from the Python backend. `result` is null when it is not running. */
export function useServer(x) {
  const [info, setInfo] = useState(null)
  const [result, setResult] = useState(null)

  useEffect(() => {
    getJson('/api/model').then(setInfo).catch(() => setInfo(null))
  }, [])

  useEffect(() => {
    if (!info) return
    const stop = new AbortController()
    const body = JSON.stringify(Object.fromEntries(info.features.map((f, j) => [f, x[j]])))
    getJson('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body, signal: stop.signal })
      .then((r) => setResult({ ...r, parts: info.features.map((f) => r.contributions[f]) }))
      .catch((e) => e.name !== 'AbortError' && setResult(null))
    return () => stop.abort()
  }, [info, x])

  return { info, result }
}
