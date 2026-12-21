// Recognition WebSocket with automatic reconnection and one-frame-in-flight backpressure.
import type { ReadyMessage, RecognitionResult, SocketStatus } from '../types'

export const FRAME_HEADER_BYTES = 12

/** Binary frame = [uint32 frame_id][float64 timestamp_ms] (little-endian) + JPEG bytes. */
export function encodeFrame(frameId: number, timestampMs: number, jpeg: ArrayBuffer): ArrayBuffer {
  const out = new Uint8Array(FRAME_HEADER_BYTES + jpeg.byteLength)
  const view = new DataView(out.buffer)
  view.setUint32(0, frameId >>> 0, true)
  view.setFloat64(4, timestampMs, true)
  out.set(new Uint8Array(jpeg), FRAME_HEADER_BYTES)
  return out.buffer
}

export interface SocketHandlers {
  onStatus: (s: SocketStatus) => void
  onReady: (m: ReadyMessage) => void
  onResult: (r: RecognitionResult) => void
  onError: (message: string) => void
}

export function wsUrl(path = '/ws/recognition'): string {
  const configuredUrl = import.meta.env.VITE_WS_URL?.trim()
  if (configuredUrl) return configuredUrl
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}${path}`
}

export class RecognitionSocket {
  private ws: WebSocket | null = null
  private retry = 0
  private retryTimer: ReturnType<typeof setTimeout> | null = null
  private closedByUser = false
  inFlight = false
  inFlightSince = 0

  private handlers: SocketHandlers
  private url: string

  constructor(handlers: SocketHandlers, url = wsUrl()) {
    this.handlers = handlers
    this.url = url
  }

  connect() {
    this.closedByUser = false
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) return
    this.handlers.onStatus('connecting')
    const ws = new WebSocket(this.url)
    ws.binaryType = 'arraybuffer'
    this.ws = ws
    ws.onopen = () => {
      if (this.ws !== ws || this.closedByUser) return
      this.retry = 0
      this.inFlight = false
      this.handlers.onStatus('open')
    }
    ws.onmessage = (ev) => {
      if (this.ws !== ws || this.closedByUser) return
      if (typeof ev.data !== 'string') return
      let msg: any
      try { msg = JSON.parse(ev.data) } catch { return }
      if (msg.type === 'result') { this.inFlight = false; this.handlers.onResult(msg) }
      else if (msg.type === 'ready') this.handlers.onReady(msg)
      else if (msg.type === 'error') {
        this.inFlight = false
        this.handlers.onError(msg.message)
        if (msg.fatal === true) {
          this.closedByUser = true
          if (this.retryTimer) { clearTimeout(this.retryTimer); this.retryTimer = null }
        }
      }
    }
    ws.onclose = () => {
      if (this.ws !== ws) return
      this.ws = null
      this.inFlight = false
      this.handlers.onStatus('closed')
      if (!this.closedByUser) this.scheduleReconnect()
    }
    ws.onerror = () => { /* onclose follows; reconnection handled there */ }
  }

  private scheduleReconnect() {
    if (this.retryTimer) return
    const delay = Math.min(30000, 1000 * 2 ** Math.min(this.retry, 5))
    this.retry += 1
    this.retryTimer = setTimeout(() => { this.retryTimer = null; if (!this.closedByUser) this.connect() }, delay)
  }

  get isOpen() { return this.ws?.readyState === WebSocket.OPEN }

  get hasInFlightFrame() {
    if (this.inFlight && performance.now() - this.inFlightSince > 3000) this.inFlight = false
    return this.inFlight
  }

  /** Returns false (frame skipped) if not connected or a frame is still being processed. */
  sendFrame(buf: ArrayBuffer): boolean {
    const now = performance.now()
    if (!this.isOpen || this.hasInFlightFrame) return false
    this.ws!.send(buf)
    this.inFlight = true
    this.inFlightSince = now
    return true
  }

  command(type: 'reset' | 'ping' | 'start_local' | 'stop_local') {
    if (this.isOpen) this.ws!.send(JSON.stringify({ type }))
  }

  close() {
    this.closedByUser = true
    if (this.retryTimer) { clearTimeout(this.retryTimer); this.retryTimer = null }
    const ws = this.ws
    this.ws = null
    if (ws) {
      ws.onopen = null
      ws.onmessage = null
      ws.onerror = null
      ws.onclose = null
      ws.close()
    }
    this.handlers.onStatus('closed')
  }
}
