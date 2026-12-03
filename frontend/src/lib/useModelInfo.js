import { useEffect, useState } from 'react'
import { api } from './api.js'

// Crops and class count come from the trained model (GET /classes), so the UI never hard-codes them.
// The cache is refreshed after 30 s, so a retrained model (e.g. new crops) shows up without a hard reload.
const TTL_MS = 30_000
let cached = null
let cachedAt = 0

export function loadModelInfo() {
  if (!cached || Date.now() - cachedAt > TTL_MS) {
    cachedAt = Date.now()
    cached = api.classes()
      .then((d) => ({ nClasses: d.n_classes, crops: Object.keys(d.crops).sort(), byCrop: d.crops }))
      .catch(() => { cached = null; return null })
  }
  return cached
}

export function useModelInfo() {
  const [info, setInfo] = useState(null)
  useEffect(() => {
    let alive = true
    loadModelInfo().then((v) => alive && setInfo(v))
    return () => { alive = false }
  }, [])
  return info
}

export const pairwiseSvms = (k) => (k * (k - 1)) / 2
