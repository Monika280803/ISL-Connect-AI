import { createRef } from 'react'
import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import CameraPanel from '../components/CameraPanel'
import type { useCamera } from '../hooks/useCamera'

vi.mock('../lib/overlay', () => ({ drawLandmarks: vi.fn() }))

const camera = {
  videoRef: createRef<HTMLVideoElement>(),
  status: 'off' as const,
  error: null,
  mode: 'browser' as const,
  devices: [],
  deviceId: '',
  videoSize: { w: 0, h: 0 },
  localBackend: null,
  start: vi.fn(),
  stop: vi.fn(),
  restart: vi.fn(),
  selectDevice: vi.fn(),
  switchMode: vi.fn(),
} satisfies ReturnType<typeof useCamera>

describe('CameraPanel frame consent', () => {
  it('prevents starting the camera until frame-processing consent is given', () => {
    const onFrameConsentChange = vi.fn()
    const props = {
      cam: camera,
      result: null,
      showLandmarks: true,
      setShowLandmarks: vi.fn(),
      mirror: true,
      setMirror: vi.fn(),
      status: 'camera_off' as const,
      frameConsent: false,
      onFrameConsentChange,
    }
    const { rerender } = render(<CameraPanel {...props} />)

    const start = screen.getByRole('button', { name: /start camera/i })
    expect(start).toBeDisabled()
    fireEvent.click(start)
    expect(camera.start).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('checkbox', { name: /agree to process camera frames/i }))
    expect(onFrameConsentChange).toHaveBeenCalledWith(true)
    rerender(<CameraPanel {...props} frameConsent={true} />)
    const consentedStart = screen.getByRole('button', { name: /start camera/i })
    expect(consentedStart).toBeEnabled()
    fireEvent.click(consentedStart)
    expect(camera.start).toHaveBeenCalledOnce()
  })
})
