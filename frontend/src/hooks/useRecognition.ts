/**
 * Connects to WS /ws/recognition and streams sampled camera frames.
 * - The socket connects when the Translate page opens, independent of the camera.
 * - Frames are taken from the <video> element (UN-mirrored), downscaled to 640 px wide, JPEG-encoded.
 * - At most `targetFps` frames/s and only one frame in flight (backpressure).
 * - Recognition problems never stop or restart the camera.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { encodeFrame, RecognitionSocket } from '../services/websocket'
import type { CameraMode, CameraStatus, ReadyMessage, RecognitionResult, SocketStatus } from '../types'

const SEND_WIDTH = 640
const JPEG_QUALITY = 0.7

interface Options {
  videoRef: React.RefObject<HTMLVideoElement | null>
  cameraStatus: CameraStatus
  cameraMode: CameraMode
  frameConsent: boolean
  targetFps?: number
  onAccepted: (label: string) => void
}

export function useRecognition({ videoRef, cameraStatus, cameraMode, frameConsent, targetFps = 12, onAccepted }: Options) {
  const [socketStatus, setSocketStatus] = useState<SocketStatus>('connecting')
  const [ready, setReady] = useState<ReadyMessage | null>(null)
  const [result, setResult] = useState<RecognitionResult | null>(null)
  const [lastError, setLastError] = useState<string | null>(null)
  const [framesSent, setFramesSent] = useState(0)
  const [lastAccepted, setLastAccepted] = useState<{ label: string; at: number } | null>(null)
  const sockRef = useRef<RecognitionSocket | null>(null)
  const disposeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const activeRef = useRef(false)
  const onAcceptedRef = useRef(onAccepted)
  onAcceptedRef.current = onAccepted
  const frameIdRef = useRef(0)
  const sentRef = useRef(0)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    if (disposeTimerRef.current) {
      clearTimeout(disposeTimerRef.current)
      disposeTimerRef.current = null
    }
    activeRef.current = true
    let sock = sockRef.current
    if (!sock) {
      sock = new RecognitionSocket({
        onStatus: (status) => {
          if (!activeRef.current) return
          setSocketStatus(status)
          if (status === 'connecting') {
            setReady(null)
            setResult(null)
            setLastError(null)
          }
        },
        onReady: (m) => { if (activeRef.current) setReady(m) },
        onResult: (r) => {
          if (!activeRef.current) return
          setResult(r)
          if (r.error) setLastError(r.error)
          if (r.accepted_gesture) {
            setLastAccepted({ label: r.accepted_gesture, at: Date.now() })
            onAcceptedRef.current(r.accepted_gesture)
          }
        },
        onError: (m) => { if (activeRef.current) setLastError(m) },
      })
      sockRef.current = sock
    }
    sock.connect()
    return () => {
      activeRef.current = false
      // StrictMode immediately re-runs effects; defer teardown so that setup can reuse this socket.
      disposeTimerRef.current = setTimeout(() => {
        disposeTimerRef.current = null
        if (sockRef.current === sock) {
          sock.close()
          sockRef.current = null
        }
      }, 0)
    }
  }, [])

  // switch backend between browser frames and the local OpenCV camera
  useEffect(() => {
    const sock = sockRef.current
    if (!sock || socketStatus !== 'open') return
    if (cameraMode === 'local_opencv' && cameraStatus === 'ready') sock.command('start_local')
    else sock.command('stop_local')
  }, [cameraMode, cameraStatus, socketStatus])

  // clear the temporal buffer whenever the camera (re)starts, so old frames are never mixed in
  useEffect(() => {
    if (cameraStatus === 'ready') sockRef.current?.command('reset')
    if (cameraStatus !== 'ready') setResult(null)
  }, [cameraStatus])

  // frame sampling loop (browser camera only)
  useEffect(() => {
    if (!frameConsent || cameraStatus !== 'ready' || cameraMode !== 'browser' || socketStatus !== 'open') return
    let cancelled = false
    let busyEncoding = false
    const interval = 1000 / targetFps
    const timer = setInterval(() => {
      const video = videoRef.current
      const sock = sockRef.current
      if (cancelled || busyEncoding || !video || !sock || sock.hasInFlightFrame || video.readyState < 2 || !video.videoWidth) return
      if (!canvasRef.current) canvasRef.current = document.createElement('canvas')
      const c = canvasRef.current
      const scale = Math.min(1, SEND_WIDTH / video.videoWidth)
      c.width = Math.round(video.videoWidth * scale)
      c.height = Math.round(video.videoHeight * scale)
      const ctx = c.getContext('2d')
      if (!ctx) return
      ctx.drawImage(video, 0, 0, c.width, c.height) // un-mirrored pixels (CSS mirroring is display-only)
      const ts = performance.now()
      busyEncoding = true
      c.toBlob(async (blob) => {
        try {
          if (!blob || cancelled) return
          const buf = await blob.arrayBuffer()
          if (cancelled) return
          frameIdRef.current = (frameIdRef.current + 1) >>> 0
          if (sock.sendFrame(encodeFrame(frameIdRef.current, ts, buf))) {
            sentRef.current += 1
            if (sentRef.current % 5 === 0) setFramesSent(sentRef.current)
          }
        } finally { busyEncoding = false }
      }, 'image/jpeg', JPEG_QUALITY)
    }, interval)
    return () => { cancelled = true; clearInterval(timer) }
  }, [frameConsent, cameraStatus, cameraMode, socketStatus, targetFps, videoRef])

  const reconnect = useCallback(() => { sockRef.current?.close(); sockRef.current?.connect() }, [])
  const resetBuffer = useCallback(() => sockRef.current?.command('reset'), [])

  return { socketStatus, ready, result, lastError, framesSent, lastAccepted, reconnect, resetBuffer }
}
