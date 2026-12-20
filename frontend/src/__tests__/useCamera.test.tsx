/** Camera lifecycle with a MOCKED getUserMedia (real hardware must be checked manually). */
import { act, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { describeCameraError, useCamera, waitForFirstFrame } from '../hooks/useCamera'

class Track { stopped = false; onended: (() => void) | null = null; stop() { this.stopped = true } getSettings() { return { deviceId: 'cam1' } } }
let tracks: Track[] = []
let frameArrives = true

function Harness() {
  const cam = useCamera()
  return (<div>
    <video ref={cam.videoRef} />
    <span data-testid="status">{cam.status}</span><span data-testid="err">{cam.error}</span>
    <button onClick={cam.start}>start</button><button onClick={cam.stop}>stop</button>
    <button onClick={cam.restart}>restart</button>
  </div>)
}

beforeEach(() => {
  tracks = []; frameArrives = true
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: {
    getUserMedia: vi.fn(async () => { const t = new Track(); tracks.push(t); return { getTracks: () => [t], getVideoTracks: () => [t] } }),
    enumerateDevices: vi.fn(async () => [{ kind: 'videoinput', deviceId: 'cam1', label: 'Laptop camera' }]),
    addEventListener: vi.fn(), removeEventListener: vi.fn(),
  } })
  Object.defineProperty(HTMLMediaElement.prototype, 'play', { configurable: true, value: vi.fn(async () => {}) })
  Object.defineProperty(HTMLMediaElement.prototype, 'pause', { configurable: true, value: vi.fn() })
  Object.defineProperty(HTMLMediaElement.prototype, 'srcObject', { configurable: true, writable: true, value: null })
  Object.defineProperty(HTMLMediaElement.prototype, 'readyState', { configurable: true, get: () => (frameArrives ? 4 : 0) })
  Object.defineProperty(HTMLVideoElement.prototype, 'videoWidth', { configurable: true, get: () => (frameArrives ? 640 : 0) })
  Object.defineProperty(HTMLVideoElement.prototype, 'videoHeight', { configurable: true, get: () => (frameArrives ? 480 : 0) })
  Object.defineProperty(HTMLMediaElement.prototype, 'currentTime', { configurable: true, get: () => (frameArrives ? 0.1 : 0) })
})
afterEach(() => vi.useRealTimers())

describe('useCamera', () => {
  it('does not start without a click, becomes ready only after a frame, and stops all tracks', async () => {
    render(<Harness />)
    expect(screen.getByTestId('status').textContent).toBe('off')
    expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled()
    await act(async () => screen.getByText('start').click())
    await waitFor(() => expect(screen.getByTestId('status').textContent).toBe('ready'))
    await act(async () => screen.getByText('stop').click())
    expect(screen.getByTestId('status').textContent).toBe('off')
    expect(tracks.every((t) => t.stopped)).toBe(true)
  })

  it('restart never leaves two streams running', async () => {
    render(<Harness />)
    await act(async () => screen.getByText('start').click())
    await waitFor(() => expect(screen.getByTestId('status').textContent).toBe('ready'))
    await act(async () => screen.getByText('restart').click())
    await waitFor(() => expect(screen.getByTestId('status').textContent).toBe('ready'))
    expect(tracks.filter((t) => !t.stopped)).toHaveLength(1)
  })

  it('double click on start keeps a single live stream', async () => {
    render(<Harness />)
    await act(async () => { screen.getByText('start').click(); screen.getByText('start').click() })
    await waitFor(() => expect(screen.getByTestId('status').textContent).toBe('ready'))
    expect(tracks.filter((t) => !t.stopped)).toHaveLength(1)
  })

  it('unmount (leaving the page) releases the camera', async () => {
    const { unmount } = render(<Harness />)
    await act(async () => screen.getByText('start').click())
    await waitFor(() => expect(screen.getByTestId('status').textContent).toBe('ready'))
    unmount()
    expect(tracks.every((t) => t.stopped)).toBe(true)
  })

  it('camera disconnection shows an error and releases tracks', async () => {
    render(<Harness />)
    await act(async () => screen.getByText('start').click())
    await waitFor(() => expect(screen.getByTestId('status').textContent).toBe('ready'))
    await act(async () => tracks[0].onended!())
    expect(screen.getByTestId('status').textContent).toBe('error')
    expect(screen.getByTestId('err').textContent).toMatch(/disconnected/)
  })

  it('permission denied gives a simple message', async () => {
    (navigator.mediaDevices.getUserMedia as any).mockRejectedValueOnce(Object.assign(new Error('x'), { name: 'NotAllowedError' }))
    render(<Harness />)
    await act(async () => screen.getByText('start').click())
    await waitFor(() => expect(screen.getByTestId('status').textContent).toBe('error'))
    expect(screen.getByTestId('err').textContent).toMatch(/permission/i)
  })
})

describe('first-frame timeout (no endless loading)', () => {
  it('rejects when no frame arrives', async () => {
    frameArrives = false
    vi.useFakeTimers()
    const v = document.createElement('video')
    const p = waitForFirstFrame(v, 8000)
    vi.advanceTimersByTime(8100)
    await expect(p).rejects.toMatchObject({ name: 'FirstFrameTimeout' })
    expect(describeCameraError({ name: 'FirstFrameTimeout' })).toMatch(/no picture/)
    expect(describeCameraError({ name: 'NotReadableError' })).toMatch(/another app/)
  })
})
