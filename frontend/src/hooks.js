import { useEffect, useRef, useState } from 'react'

export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches
export const ease = (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2)

/** Live size of an element. */
export function useSize() {
  const ref = useRef(null)
  const [size, setSize] = useState({ w: 0, h: 0 })
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setSize({ w: Math.round(e.contentRect.width), h: Math.round(e.contentRect.height) }))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return [ref, size]
}

/** A step counter 0..last that can be played, paused and scrubbed. */
export function useSteps(last, ms) {
  const [raw, setK] = useState(0)
  const [playing, setPlaying] = useState(false)
  const k = Math.min(raw, last)
  useEffect(() => {
    if (!playing) return
    if (k >= last) { setPlaying(false); return }
    const t = setTimeout(() => setK(k + 1), ms)
    return () => clearTimeout(t)
  }, [playing, k, last, ms])
  return {
    k, playing,
    set: (v) => { setPlaying(false); setK(v) },
    toggle: () => { if (!playing && k >= last) setK(0); setPlaying(!playing) },
  }
}

/** Numbers that glide to their new value. */
export function useTween(target, ms = 650) {
  const [value, setValue] = useState(target)
  const now = useRef(target)
  const key = target.join()
  useEffect(() => {
    const from = now.current
    if (from.join() === key) return
    const show = (v) => { now.current = v; setValue(v) }
    if (reducedMotion()) { show(target); return }
    const t0 = performance.now()
    let id = requestAnimationFrame(function tick(t) {
      const u = Math.min(1, Math.max(0, (t - t0) / ms))
      show(u === 1 ? target : target.map((v, i) => from[i] + (v - from[i]) * ease(u)))
      if (u < 1) id = requestAnimationFrame(tick)
    })
    return () => cancelAnimationFrame(id)
  }, [key])
  return value
}
