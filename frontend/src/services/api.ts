// REST calls to the local FastAPI backend (proxied by Vite, so paths are same-origin).
import type { GestureInfo, Health } from '../types'

async function getJson<T>(path: string, timeoutMs = 5000): Promise<T> {
  const ctrl = new AbortController()
  const t = setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    const res = await fetch(path, { signal: ctrl.signal })
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
    return (await res.json()) as T
  } finally {
    clearTimeout(t)
  }
}

async function postJson<T>(path: string, body?: unknown, timeoutMs = 10000): Promise<T> {
  const ctrl = new AbortController()
  const t = setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    const res = await fetch(path, {
      method: 'POST', signal: ctrl.signal,
      headers: { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
    const data = await res.json().catch(() => ({}))
    if (!res.ok) throw new Error((data as { detail?: string }).detail || `${res.status}`)
    return data as T
  } finally {
    clearTimeout(t)
  }
}

export const api = {
  health: () => getJson<Health>('/api/health', 3000),
  gestures: () => getJson<GestureInfo[]>('/api/gestures'),
  modelInfo: () => getJson<Record<string, unknown>>('/api/model/info'),
  performance: () => getJson<Record<string, any>>('/api/model/performance'),
  history: () => getJson<Record<string, any>>('/api/model/history'),
  confusion: () => getJson<{ labels: string[]; matrix: number[][] }>('/api/model/confusion-matrix'),
  localCameraStart: () => postJson<{ active: boolean; backend: string | null; error: string | null }>('/api/camera/local/start'),
  localCameraStop: () => postJson<{ active: boolean }>('/api/camera/local/stop'),
  speechStatus: () => getJson<{ available: boolean; error: string | null }>('/api/speech/status', 8000),
  speakOffline: (text: string, rate?: number) => postJson<{ speaking: boolean }>('/api/speech/speak', { text, rate }),
}
