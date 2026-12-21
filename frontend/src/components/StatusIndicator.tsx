import { AlertTriangle, CameraOff, CheckCircle2, Hand, Loader2, Sparkles, Unplug, RotateCcw } from 'lucide-react'
import type { CameraStatus, RecognitionResult, SocketStatus } from '../types'

export type FriendlyStatus =
  | 'camera_off' | 'starting' | 'connecting' | 'ready' | 'looking' | 'recognized' | 'try_again'
  | 'camera_unavailable' | 'disconnected' | 'model_missing'

const STYLE: Record<FriendlyStatus, { text: string; icon: typeof Hand; cls: string; spin?: boolean }> = {
  camera_off: { text: 'Camera is off', icon: CameraOff, cls: 'bg-slate-100 text-slate-800 border-slate-300' },
  starting: { text: 'Starting your camera…', icon: Loader2, cls: 'bg-brand-sky text-sky-900 border-sky-300', spin: true },
  connecting: { text: 'Connecting to recognition service…', icon: Loader2, cls: 'bg-brand-sky text-sky-900 border-sky-300', spin: true },
  ready: { text: 'Ready! Show a sign', icon: Sparkles, cls: 'bg-brand-lavender text-violet-900 border-violet-300' },
  looking: { text: 'Looking for your hands', icon: Hand, cls: 'bg-brand-yellow text-amber-900 border-amber-300' },
  recognized: { text: 'Sign recognized', icon: CheckCircle2, cls: 'bg-emerald-100 text-emerald-900 border-emerald-400' },
  try_again: { text: 'Please try the sign again', icon: RotateCcw, cls: 'bg-brand-pink text-pink-900 border-pink-300' },
  camera_unavailable: { text: 'Camera unavailable', icon: AlertTriangle, cls: 'bg-red-50 text-red-800 border-red-300' },
  disconnected: { text: 'Recognition service disconnected', icon: Unplug, cls: 'bg-orange-50 text-orange-900 border-orange-300' },
  model_missing: { text: 'Recognition model is not ready', icon: AlertTriangle, cls: 'bg-orange-50 text-orange-900 border-orange-300' },
}

export function friendlyStatus(camera: CameraStatus, socket: SocketStatus, r: RecognitionResult | null,
                               recentlyAccepted: boolean, recentLowConfidence: boolean): FriendlyStatus {
  if (camera === 'error') return 'camera_unavailable'
  if (camera === 'off') return 'camera_off'
  if (camera === 'starting') return 'starting'
  if (socket === 'connecting') return 'connecting'
  if (socket !== 'open') return 'disconnected'
  if (recentlyAccepted) return 'recognized'
  if (r && !r.model_loaded) return 'model_missing'
  if (!r) return 'ready'
  if (r.hands_detected === 0) return 'looking'
  if (recentLowConfidence) return 'try_again'
  return 'ready'
}

export default function StatusIndicator({ status }: { status: FriendlyStatus }) {
  const s = STYLE[status]
  const Icon = s.icon
  return (
    <div role="status" aria-live="polite"
      className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-base font-semibold ${s.cls}`}>
      <Icon className={`h-5 w-5 ${s.spin ? 'animate-spin' : ''}`} aria-hidden />
      {s.text}
    </div>
  )
}
