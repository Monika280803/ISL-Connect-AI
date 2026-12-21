import { StrictMode, type ReactNode } from 'react'
import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useRecognition } from '../hooks/useRecognition'
import { encodeFrame, RecognitionSocket } from '../services/websocket'

class MockWebSocket {
  static instances: MockWebSocket[] = []
  static CONNECTING = 0
  static OPEN = 1
  static CLOSING = 2
  static CLOSED = 3

  readyState = MockWebSocket.CONNECTING
  binaryType = ''
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onerror: (() => void) | null = null
  onclose: (() => void) | null = null
  send = vi.fn()
  close = vi.fn(() => { this.readyState = MockWebSocket.CLOSED })

  constructor(readonly url: string) {
    MockWebSocket.instances.push(this)
  }
}

afterEach(() => {
  if (vi.isFakeTimers()) vi.runOnlyPendingTimers()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  MockWebSocket.instances = []
})

describe('useRecognition WebSocket lifecycle', () => {
  it('keeps one connecting socket through StrictMode effect replay and closes it on unmount', () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', MockWebSocket)
    const wrapper = ({ children }: { children: ReactNode }) => <StrictMode>{children}</StrictMode>

    const { unmount } = renderHook(() => useRecognition({
      videoRef: { current: null },
      cameraStatus: 'off',
      cameraMode: 'browser',
      frameConsent: false,
      onAccepted: vi.fn(),
    }), { wrapper })

    expect(MockWebSocket.instances).toHaveLength(1)
    expect(MockWebSocket.instances[0].readyState).toBe(MockWebSocket.CONNECTING)
    expect(MockWebSocket.instances[0].close).not.toHaveBeenCalled()

    unmount()
    act(() => { vi.runOnlyPendingTimers() })
    expect(MockWebSocket.instances[0].close).toHaveBeenCalledOnce()
  })

  it('sends frames only while open and allows only one frame in flight', () => {
    vi.stubGlobal('WebSocket', MockWebSocket)
    const socket = new RecognitionSocket({
      onStatus: vi.fn(),
      onReady: vi.fn(),
      onResult: vi.fn(),
      onError: vi.fn(),
    })
    socket.connect()
    const ws = MockWebSocket.instances[0]
    const frame = encodeFrame(1, 0, new ArrayBuffer(1))

    expect(socket.sendFrame(frame)).toBe(false)
    ws.readyState = MockWebSocket.OPEN
    ws.onopen?.()
    expect(socket.sendFrame(frame)).toBe(true)
    expect(socket.sendFrame(frame)).toBe(false)
    expect(socket.hasInFlightFrame).toBe(true)
    vi.spyOn(performance, 'now').mockReturnValue(socket.inFlightSince + 3001)
    expect(socket.hasInFlightFrame).toBe(false)
    expect(ws.send).toHaveBeenCalledOnce()
    socket.close()
  })

  it('does not reconnect after the server reports a fatal error', () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', MockWebSocket)
    const socket = new RecognitionSocket({
      onStatus: vi.fn(),
      onReady: vi.fn(),
      onResult: vi.fn(),
      onError: vi.fn(),
    })
    socket.connect()
    const ws = MockWebSocket.instances[0]
    ws.readyState = MockWebSocket.OPEN
    ws.onopen?.()
    ws.onmessage?.({ data: JSON.stringify({ type: 'error', message: 'session limit', fatal: true }) })
    ws.readyState = MockWebSocket.CLOSED
    ws.onclose?.()
    vi.advanceTimersByTime(20_000)

    expect(MockWebSocket.instances).toHaveLength(1)
    socket.close()
  })
})
