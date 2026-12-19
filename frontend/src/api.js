import { useEffect, useState } from 'react'

const CAN_BE_MISSING = [1, 2, 3, 4, 5] // a 0 in these means "not measured"

/** The model trained by backend/train.py, or null if the backend cannot be reached. */
export function useTrained() {
  const [record, setRecord] = useState(null)
  useEffect(() => {
    fetch('/api/model')
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then(setRecord)
      .catch(() => {})
  }, [])
  return record
}

/** Same formula as DiabetesModel.contributions in backend/model.py, done here so dragging is instant. */
export function contributions({ fill, mean, sd, coef }, x) {
  const missing = CAN_BE_MISSING.map((j) => x[j] === 0)
  const row = x.map((v, j) => (missing[CAN_BE_MISSING.indexOf(j)] ? fill[CAN_BE_MISSING.indexOf(j)] : v))
  const parts = row.map((v, j) => (coef[j + 1] * (v - mean[j])) / sd[j])
  if (coef.length > 9) // models with "missing" flags: each flag counts towards its measurement
    CAN_BE_MISSING.forEach((j, k) => { parts[j] += (coef[9 + k] * (missing[k] - mean[8 + k])) / sd[8 + k] })
  return parts
}
