/**
 * Browser camera with navigator.mediaDevices.getUserMedia + a native <video> element.
 *
 * Design rules (fixes for the old Streamlit-WebRTC problems):
 *  - The camera is independent of the backend: preview works even if recognition is down.
 *  - Only started by a user click. Never restarted by recognition state changes.
 *  - "Ready" is reported only after a REAL video frame has been decoded (not when the LED turns on).
 *  - A first-frame timeout prevents endless loading.
 *  - Every start gets a token; a stale/duplicate start stops its own stream (safe in React Strict Mode).
 *  - All tracks are stopped on Stop, camera switch, unmount (leaving the page) and errors.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { CameraMode, CameraStatus } from '../types'
import { api } from '../services/api'

export const FIRST_FRAME_TIMEOUT_MS = 8000

export function describeCameraError(err: unknown): string {
  const name = (err as { name?: string })?.name || ''
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Camera permission was blocked. Click the camera icon in the address bar, choose Allow, then try again.'
    case 'NotReadableError':
    case 'TrackStartError':
      return 'The camera is being used by another app (Zoom, Teams, Camera app...). Close it and try again.'
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'No camera was found. Connect a camera and try again.'
    case 'OverconstrainedError':
      return 'The selected camera does not support the requested settings.'
    case 'FirstFrameTimeout':
      return 'The camera turned on but no picture arrived. Close other camera apps, then press Restart.'
    case 'NotSupported':
      return 'This browser cannot use the camera here. Use Chrome or Edge at http://localhost:5173.'
    default:
      return `The camera could not start${(err as Error)?.message ? `: ${(err as Error).message}` : '.'}`
  }
}

/** Resolves once the video element has decoded at least one real frame. */
export function waitForFirstFrame(video: HTMLVideoElement, timeoutMs: number): Promise<void> {
  return new Promise((resolve, reject) => {
    let done = false
    const finish = (ok: boolean) => {
      if (done) return
      done = true
      clearTimeout(timer)
      clearInterval(poll)
      if (ok) resolve()
      else { const e = new Error('no video frames'); e.name = 'FirstFrameTimeout'; reject(e) }
    }
    const timer = setTimeout(() => finish(false), timeoutMs)
    const hasFrame = () => video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0
    const v = video as HTMLVideoElement & { requestVideoFrameCallback?: (cb: () => void) => number }
    if (typeof v.requestVideoFrameCallback === 'function') v.requestVideoFrameCallback(() => finish(true))
    const poll = setInterval(() => { if (hasFrame() && video.currentTime > 0) finish(true) }, 100)
  })
}

export function useCamera() {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const tokenRef = useRef(0)
  const [status, setStatus] = useState<CameraStatus>('off')
  const [mode, setMode] = useState<CameraMode>('browser')
  const [error, setError] = useState<string | null>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [deviceId, setDeviceId] = useState<string>('')
  const [videoSize, setVideoSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 })
  const [localBackend, setLocalBackend] = useState<string | null>(null)

  const releaseStream = useCallback(() => {
    const s = streamRef.current
    streamRef.current = null
    s?.getTracks().forEach((t) => { t.onended = null; t.stop() })
    const v = videoRef.current
    if (v) { v.pause(); v.srcObject = null }
  }, [])

  const refreshDevices = useCallback(async () => {
    try {
      const all = await navigator.mediaDevices.enumerateDevices()
      setDevices(all.filter((d) => d.kind === 'videoinput'))
    } catch { /* not fatal */ }
  }, [])

  const stop = useCallback(async () => {
    tokenRef.current += 1 // invalidates any start in progress
    releaseStream()
    if (mode === 'local_opencv') {
      try { await api.localCameraStop() } catch { /* backend may be down */ }
      setLocalBackend(null)
    }
    setStatus('off')
    setError(null)
  }, [releaseStream, mode])

  const startBrowser = useCallback(async (id?: string) => {
    const token = ++tokenRef.current
    releaseStream() // never two streams at once
    setError(null)
    setStatus('starting')
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        const e = new Error('getUserMedia unavailable'); e.name = 'NotSupported'; throw e
      }
      const chosen = id ?? deviceId
      const constraints: MediaStreamConstraints = {
        audio: false,
        video: {
          ...(chosen ? { deviceId: { exact: chosen } } : { facingMode: 'user' }),
          width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 },
        },
      }
      let stream: MediaStream
      try {
        stream = await navigator.mediaDevices.getUserMedia(constraints)
      } catch (e) {
        if ((e as Error).name !== 'OverconstrainedError') throw e
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      }
      if (token !== tokenRef.current) { stream.getTracks().forEach((t) => t.stop()); return } // superseded
      streamRef.current = stream
      const track = stream.getVideoTracks()[0]
      track.onended = () => {
        if (token !== tokenRef.current) return
        releaseStream()
        setStatus('error')
        setError('The camera was disconnected or taken by another app. Press Restart.')
      }
      const video = videoRef.current
      if (!video) throw new Error('video element missing')
      video.muted = true
      video.playsInline = true
      video.autoplay = true
      video.srcObject = stream
      await video.play().catch(() => { /* autoplay with muted should work; frame check below decides */ })
      await waitForFirstFrame(video, FIRST_FRAME_TIMEOUT_MS)
      if (token !== tokenRef.current) return
      setVideoSize({ w: video.videoWidth, h: video.videoHeight })
      setStatus('ready')
      const settings = track.getSettings()
      if (settings.deviceId) setDeviceId(settings.deviceId)
      refreshDevices() // labels become available after permission
    } catch (e) {
      if (token !== tokenRef.current) return
      releaseStream()
      setStatus('error')
      setError(describeCameraError(e))
    }
  }, [deviceId, refreshDevices, releaseStream])

  const startLocal = useCallback(async () => {
    const token = ++tokenRef.current
    releaseStream()
    setError(null)
    setStatus('starting')
    try {
      const st = await api.localCameraStart()
      if (token !== tokenRef.current) return
      if (!st.active) throw new Error(st.error || 'local camera did not start')
      setLocalBackend(st.backend)
      setVideoSize({ w: 640, h: 480 })
      setStatus('ready')
    } catch (e) {
      if (token !== tokenRef.current) return
      setStatus('error')
      setError(`Computer camera (OpenCV) could not start: ${(e as Error).message}`)
    }
  }, [releaseStream])

  const start = useCallback(() => (mode === 'browser' ? startBrowser() : startLocal()), [mode, startBrowser, startLocal])

  const restart = useCallback(async () => { await stop(); await start() }, [stop, start])

  const selectDevice = useCallback(async (id: string) => {
    setDeviceId(id)
    if (status === 'ready' || status === 'starting') await startBrowser(id) // stops old tracks first
  }, [status, startBrowser])

  const switchMode = useCallback(async (m: CameraMode) => {
    if (m === mode) return
    await stop() // never run browser + OpenCV capture together
    if (mode === 'local_opencv') { try { await api.localCameraStop() } catch { /* ignore */ } }
    setMode(m)
  }, [mode, stop])

  useEffect(() => {
    refreshDevices()
    const md = navigator.mediaDevices
    md?.addEventListener?.('devicechange', refreshDevices)
    return () => md?.removeEventListener?.('devicechange', refreshDevices)
  }, [refreshDevices])

  // leaving the Translate page (unmount) releases the camera
  const modeRef = useRef(mode)
  modeRef.current = mode
  useEffect(() => () => {
    tokenRef.current += 1
    const s = streamRef.current
    streamRef.current = null
    s?.getTracks().forEach((t) => t.stop())
    if (modeRef.current === 'local_opencv') api.localCameraStop().catch(() => undefined)
  }, [])

  return {
    videoRef, status, error, mode, devices, deviceId, videoSize, localBackend,
    start, stop, restart, selectDevice, switchMode,
  }
}
