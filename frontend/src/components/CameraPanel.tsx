import { useEffect, useRef } from 'react'
import { Camera, CameraOff, Loader2, RefreshCw, Settings2, Video } from 'lucide-react'
import { drawLandmarks } from '../lib/overlay'
import { backendUrl } from '../services/api'
import type { useCamera } from '../hooks/useCamera'
import type { RecognitionResult } from '../types'
import StatusIndicator, { type FriendlyStatus } from './StatusIndicator'

type Cam = ReturnType<typeof useCamera>

interface Props {
  cam: Cam
  result: RecognitionResult | null
  showLandmarks: boolean
  setShowLandmarks: (v: boolean) => void
  mirror: boolean
  setMirror: (v: boolean) => void
  status: FriendlyStatus
  frameConsent: boolean
  onFrameConsentChange: (v: boolean) => void
}

export default function CameraPanel({
  cam, result, showLandmarks, setShowLandmarks, mirror, setMirror, status, frameConsent, onFrameConsentChange,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const isLocal = cam.mode === 'local_opencv'
  const on = cam.status === 'ready'
  const startCamera = () => { if (frameConsent) void cam.start() }
  const restartCamera = () => { if (frameConsent) void cam.restart() }

  useEffect(() => {
    const c = canvasRef.current
    if (!c) return
    drawLandmarks(c, cam.videoSize.w, cam.videoSize.h, on ? result : null, showLandmarks)
  }, [result, showLandmarks, on, cam.videoSize])

  const flip = mirror ? '-scale-x-100' : ''

  return (
    <section aria-labelledby="camera-title" className="card flex flex-col bg-white p-3">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h2 id="camera-title" className="flex items-center gap-2 text-xl font-bold text-brand-navy">
          <Video className="h-6 w-6 text-brand-indigo" aria-hidden />Your Camera
        </h2>
        <div className="ml-auto"><StatusIndicator status={status} /></div>
      </div>

      <div className="relative aspect-[4/3] w-full overflow-hidden rounded-xl bg-brand-navy max-h-[58vh]">
        {/* the <video> always exists so the stream can be attached immediately */}
        <video ref={cam.videoRef} autoPlay playsInline muted aria-label="Live camera preview"
          className={`absolute inset-0 h-full w-full object-cover ${flip} ${on && !isLocal ? '' : 'invisible'}`} />
        {isLocal && on && (
          <img src={backendUrl('/api/camera/local/stream')} alt="Live camera preview from the computer camera"
            className={`absolute inset-0 h-full w-full object-cover ${flip}`} />
        )}
        <canvas ref={canvasRef} aria-hidden className={`pointer-events-none absolute inset-0 h-full w-full ${flip}`} />

        {!on && (
          <div className="absolute inset-0 grid place-items-center p-6 text-center text-white">
            {cam.status === 'starting' ? (
              <div className="flex flex-col items-center gap-3">
                <Loader2 className="h-12 w-12 animate-spin text-sky-200" aria-hidden />
                <p className="text-lg font-semibold">Starting your camera…</p>
                <p className="text-sm text-sky-100">If your browser asks, choose <b>Allow</b>.</p>
              </div>
            ) : cam.status === 'error' ? (
              <div className="flex max-w-md flex-col items-center gap-3">
                <CameraOff className="h-12 w-12 text-red-300" aria-hidden />
                <p className="text-lg font-semibold">Camera unavailable</p>
                <p className="text-base text-slate-100">{cam.error}</p>
                <button className="btn-primary" onClick={restartCamera} disabled={!frameConsent}><RefreshCw className="h-5 w-5" aria-hidden />Try again</button>
              </div>
            ) : (
              <div className="flex flex-col items-center gap-3">
                <Camera className="h-14 w-14 text-sky-200" aria-hidden />
                <p className="text-lg font-semibold">Your camera is off</p>
                <p className="text-sm text-sky-100">Press Start Camera when you are ready to practise.</p>
              </div>
            )}
          </div>
        )}
      </div>

      <div className="mt-2 rounded-xl border border-sky-200 bg-sky-50 p-3 text-sm text-slate-800">
        <p className="mb-2">
          Camera frames are processed by the configured backend (cloud-hosted in production) for real-time sign
          recognition only after you consent. The app does not save them as recordings.
        </p>
        <label className="flex cursor-pointer items-start gap-2 font-semibold">
          <input type="checkbox" className="mt-0.5 h-5 w-5 accent-violet-700" checked={frameConsent}
            onChange={(e) => onFrameConsentChange(e.target.checked)} />
          I agree to process camera frames with the recognition backend.
        </label>
      </div>

      <div className="mt-2.5 flex flex-wrap items-center gap-2">
        {!on && cam.status !== 'starting' && (
          <button className="btn-green px-5 text-lg disabled:cursor-not-allowed disabled:opacity-50" onClick={startCamera}
            disabled={!frameConsent}><Camera className="h-5 w-5" aria-hidden />Start Camera</button>
        )}
        {cam.status === 'starting' && (
          <button className="btn-soft" onClick={cam.stop}><CameraOff className="h-5 w-5" aria-hidden />Cancel</button>
        )}
        {on && (
          <>
            <button className="btn-danger" onClick={cam.stop}><CameraOff className="h-5 w-5" aria-hidden />Stop Camera</button>
            <button className="btn-soft" onClick={restartCamera} disabled={!frameConsent}><RefreshCw className="h-5 w-5" aria-hidden />Restart</button>
          </>
        )}
        <label className="ml-auto flex cursor-pointer items-center gap-2 rounded-xl bg-brand-lavender px-3 py-2 font-semibold text-violet-900">
          <input type="checkbox" className="h-5 w-5 accent-violet-700" checked={showLandmarks}
            onChange={(e) => setShowLandmarks(e.target.checked)} />
          Show Landmarks
        </label>
      </div>

      <p className="mt-2 text-sm text-slate-700">
        Sit about an arm's length away, keep your <b>hands and shoulders</b> inside the picture, use good light, then sign at a natural speed.
      </p>

      <details className="mt-1.5 rounded-xl bg-slate-50 px-3 py-1.5">
        <summary className="flex cursor-pointer items-center gap-2 py-1 font-semibold text-slate-800">
          <Settings2 className="h-4 w-4" aria-hidden />Camera settings
        </summary>
        <div className="grid gap-3 pb-2 pt-1 sm:grid-cols-2">
          <label className="text-sm font-medium">Camera
            <select className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-2 text-base"
              value={cam.deviceId} disabled={isLocal} onChange={(e) => cam.selectDevice(e.target.value)}>
              {cam.devices.length === 0 && <option value="">Default camera</option>}
              {cam.devices.map((d, i) => <option key={d.deviceId || i} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>)}
            </select>
          </label>
          <label className="text-sm font-medium">Camera source
            <select className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-2 text-base" value={cam.mode}
              onChange={(e) => cam.switchMode(e.target.value as Cam['mode'])}>
              <option value="browser">Browser camera (recommended)</option>
              <option value="local_opencv">Computer camera via app (fallback)</option>
            </select>
          </label>
          <label className="flex items-center gap-2 text-sm font-medium">
            <input type="checkbox" className="h-5 w-5" checked={mirror} onChange={(e) => setMirror(e.target.checked)} />
            Mirror the preview (display only – recognition always uses the original image)
          </label>
          <p className="text-sm text-slate-600">
            Active mode: <b>{isLocal ? `Computer camera (OpenCV${cam.localBackend ? `, ${cam.localBackend}` : ''})` : 'Browser camera'}</b>
          </p>
        </div>
      </details>
    </section>
  )
}
