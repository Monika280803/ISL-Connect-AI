import { Bug, RotateCcw } from 'lucide-react'
import { REASON_TEXT } from '../lib/text'
import type { CameraMode, CameraStatus, ReadyMessage, RecognitionResult, SocketStatus } from '../types'

interface Props {
  cameraMode: CameraMode
  cameraStatus: CameraStatus
  socketStatus: SocketStatus
  ready: ReadyMessage | null
  result: RecognitionResult | null
  framesSent: number
  lastError: string | null
  cameraError: string | null
  onReset: () => void
  onReconnect: () => void
}

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-3 border-b border-slate-200 py-0.5">
      <dt className="text-slate-600">{k}</dt><dd className="text-right font-mono font-semibold text-slate-900">{v}</dd>
    </div>
  )
}

export default function DiagnosticsPanel(p: Props) {
  const r = p.result
  const na = 'Not available'
  return (
    <details className="card bg-white px-3 py-1.5">
      <summary className="flex cursor-pointer items-center gap-2 py-1 font-semibold text-slate-800">
        <Bug className="h-4 w-4" aria-hidden />Developer Diagnostics (advanced details)
      </summary>
      <div className="grid gap-x-6 pb-2 pt-1 text-sm md:grid-cols-3">
        <dl>
          <Row k="Camera mode" v={p.cameraMode === 'browser' ? 'browser (getUserMedia)' : 'local OpenCV'} />
          <Row k="Camera status" v={p.cameraStatus} />
          <Row k="Backend WebSocket" v={p.socketStatus} />
          <Row k="Frames sent (browser)" v={p.framesSent} />
          <Row k="Frames received (server)" v={r?.frames_received ?? na} />
          <Row k="Frames processed" v={r?.frames_processed ?? na} />
          <Row k="Frames dropped (backpressure)" v={r?.frames_dropped ?? na} />
          <Row k="Processing FPS" v={r ? r.processing_fps.toFixed(1) : na} />
        </dl>
        <dl>
          <Row k="Model loaded" v={p.ready ? String(p.ready.model_loaded) : na} />
          <Row k="Model input shape" v={p.ready ? `(batch, ${p.ready.sequence_length}, 225)` : na} />
          <Row k="Hands detected" v={r?.hands_detected ?? na} />
          <Row k="Pose detected" v={r ? String(r.pose_detected) : na} />
          <Row k="Buffer frames" v={r ? `${r.buffer_frames} (resampled to ${r.expected_sequence_length})` : na} />
          <Row k="Buffer span / window" v={r ? `${Math.round(r.buffer_span_ms)} / ${Math.round(r.window_ms)} ms` : na} />
          <Row k="Hand fraction in window" v={r?.extra?.hand_fraction != null ? String(r.extra.hand_fraction) : na} />
          <Row k="Latency (frame / model)" v={r ? `${r.processing_ms} / ${r.inference_ms} ms` : na} />
        </dl>
        <dl>
          <Row k="Raw prediction" v={r?.raw_prediction ?? '—'} />
          <Row k="Confidence (not accuracy)" v={r?.raw_prediction ? `${(r.confidence * 100).toFixed(1)}%` : '—'} />
          <Row k="Threshold" v={r ? `${(r.threshold * 100).toFixed(0)}%` : na} />
          <Row k="Stability" v={r ? `${r.stability} / ${r.stability_required}` : na} />
          <Row k="Accepted gesture" v={r?.accepted_gesture ?? '—'} />
          <Row k="Rejection reason" v={r?.rejection_reason ?? '—'} />
          <div className="py-1 text-slate-700">{r?.rejection_reason ? REASON_TEXT[r.rejection_reason] ?? '' : ''}</div>
          <div className="py-0.5">
            <span className="text-slate-600">Top 3: </span>
            {r?.top3?.length ? r.top3.map((t) => `${t.label} ${(t.confidence * 100).toFixed(1)}%`).join(' · ') : '—'}
          </div>
        </dl>
        <div className="md:col-span-3">
          <p className="mt-1 text-red-700"><b>Latest error:</b> {p.lastError || p.cameraError || p.ready?.model_error || 'none'}</p>
          <div className="mt-1.5 flex gap-2">
            <button className="btn-soft py-1.5 text-sm" onClick={p.onReset}><RotateCcw className="h-4 w-4" aria-hidden />Reset sequence buffer</button>
            <button className="btn-soft py-1.5 text-sm" onClick={p.onReconnect}>Reconnect backend</button>
          </div>
        </div>
      </div>
    </details>
  )
}
