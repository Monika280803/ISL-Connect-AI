import { describe, expect, it, vi } from 'vitest'
import { encodeFrame, FRAME_HEADER_BYTES, RecognitionSocket, wsUrl } from '../services/websocket'

describe('WebSocket URL configuration', () => {
  it('uses the configured production endpoint when provided', () => {
    vi.stubEnv('VITE_WS_URL', 'wss://isl-connect-ai-backend.onrender.com/ws/recognition')
    expect(wsUrl()).toBe('wss://isl-connect-ai-backend.onrender.com/ws/recognition')
    vi.unstubAllEnvs()
  })

  it('uses the same-origin development proxy when no production URL is configured', () => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const expected = import.meta.env.VITE_WS_URL?.trim() || `${protocol}//${window.location.host}/ws/recognition`
    expect(wsUrl()).toBe(expected)
  })
})

describe('frame encoding', () => {
  it('uses the backend header layout <uint32 id><float64 ts>', () => {
    const jpeg = new Uint8Array([0xff, 0xd8, 1, 2]).buffer
    const buf = encodeFrame(7, 1234.5, jpeg)
    const v = new DataView(buf)
    expect(v.getUint32(0, true)).toBe(7)
    expect(v.getFloat64(4, true)).toBe(1234.5)
    expect(new Uint8Array(buf, FRAME_HEADER_BYTES)).toEqual(new Uint8Array([0xff, 0xd8, 1, 2]))
  })
})

class FakeWS {
  static OPEN = 1; static CONNECTING = 0; static instances: FakeWS[] = []
  readyState = 0; sent: unknown[] = []; binaryType = ''
  onopen?: () => void; onclose?: (() => void) | null; onmessage?: (e: { data: string }) => void; onerror?: () => void
  constructor(public url: string) { FakeWS.instances.push(this) }
  send(d: unknown) { this.sent.push(d) }
  close() { this.readyState = 3 }
}

describe('RecognitionSocket backpressure and reconnection', () => {
  it('keeps only one frame in flight and reconnects after a drop', () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWS)
    const statuses: string[] = []
    const results: unknown[] = []
    const s = new RecognitionSocket({ onStatus: (x) => statuses.push(x), onReady: () => {}, onResult: (r) => results.push(r), onError: () => {} }, 'ws://x')
    s.connect()
    const ws = FakeWS.instances.at(-1)!
    ws.readyState = 1; ws.onopen!()
    expect(s.sendFrame(new ArrayBuffer(4))).toBe(true)
    expect(s.sendFrame(new ArrayBuffer(4))).toBe(false)      // still waiting for a result
    ws.onmessage!({ data: JSON.stringify({ type: 'result', frame_id: 1 }) })
    expect(results).toHaveLength(1)
    expect(s.sendFrame(new ArrayBuffer(4))).toBe(true)
    ws.readyState = 3; ws.onclose!()                          // backend restarted
    expect(statuses.at(-1)).toBe('closed')
    vi.advanceTimersByTime(1100)
    expect(FakeWS.instances.length).toBe(2)                    // reconnected
    s.close()
    vi.advanceTimersByTime(20000)
    expect(FakeWS.instances.length).toBe(2)                    // no reconnect after user close
    vi.useRealTimers(); vi.unstubAllGlobals()
  })
})
