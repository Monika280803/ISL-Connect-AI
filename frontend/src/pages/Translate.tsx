import { useCallback, useEffect, useRef, useState } from 'react'
import { Hand } from 'lucide-react'
import CameraPanel from '../components/CameraPanel'
import DiagnosticsPanel from '../components/DiagnosticsPanel'
import GestureCard from '../components/GestureCard'
import RecognitionPanel from '../components/RecognitionPanel'
import { friendlyStatus } from '../components/StatusIndicator'
import { useCamera } from '../hooks/useCamera'
import { useRecognition } from '../hooks/useRecognition'
import { useSpeech } from '../hooks/useSpeech'
import { appendWord, cleanLabel, undoLastWord } from '../lib/text'
import type { GestureInfo, HistoryEntry } from '../types'

// The five signs this prototype was built for (names only; the live list comes from the backend).
export const DEFAULT_SIGNS = ['Hello', 'Happy', 'Loud', 'Good Morning', 'Thank You']

export default function Translate({ gestures, onLearn }: { gestures: GestureInfo[]; onLearn: (id?: string) => void }) {
  const cam = useCamera()
  const speech = useSpeech()
  const [text, setText] = useState('')
  const [history, setHistory] = useState<HistoryEntry[]>([])
  const [current, setCurrent] = useState<string | null>(null)
  const [showLandmarks, setShowLandmarks] = useState(true)
  const [mirror, setMirror] = useState(true)
  const [frameConsent, setFrameConsent] = useState(false)
  const speakRef = useRef(speech)
  speakRef.current = speech

  const onAccepted = useCallback((label: string) => {
    const word = cleanLabel(label)
    setCurrent(word)
    setText((t) => appendWord(t, word))
    setHistory((h) => [...h.slice(-199), { word, time: Date.now() }])
    // Auto Speak: only the NEW word, once (the backend accepts a held sign only once)
    if (speakRef.current.settings.autoSpeak) speakRef.current.speak(word)
  }, [])

  const rec = useRecognition({
    videoRef: cam.videoRef, cameraStatus: cam.status, cameraMode: cam.mode, frameConsent, onAccepted,
  })

  const changeFrameConsent = (consent: boolean) => {
    setFrameConsent(consent)
    if (!consent) void cam.stop()
  }

  // "Please try again": the model keeps running on visible hands without accepting anything
  const lowConfRun = useRef(0)
  const [recentLow, setRecentLow] = useState(false)
  useEffect(() => {
    const r = rec.result
    if (!r || !r.ran_model) return
    if (r.accepted_gesture) lowConfRun.current = 0
    else if (r.rejection_reason === 'low_confidence') lowConfRun.current += 1
    else if (r.rejection_reason !== 'unstable') lowConfRun.current = 0
    setRecentLow(lowConfRun.current >= 10)
  }, [rec.result])

  const [, force] = useState(0)
  useEffect(() => { // re-render 2.5 s after an acceptance so "Sign recognized" disappears on time
    if (!rec.lastAccepted) return
    const t = setTimeout(() => force((x) => x + 1), 2600)
    return () => clearTimeout(t)
  }, [rec.lastAccepted])
  const recentlyAccepted = !!rec.lastAccepted && Date.now() - rec.lastAccepted.at < 2500

  const status = friendlyStatus(cam.status, rec.socketStatus, rec.result, recentlyAccepted, recentLow)
  const knownNames = gestures.length ? gestures.map((g) => g.display_name) : DEFAULT_SIGNS
  const cards = gestures.length
    ? gestures.map((g) => ({ name: g.display_name, id: g.id, image: g.contact_sheet }))
    : DEFAULT_SIGNS.map((n) => ({ name: n, id: undefined as string | undefined, image: null }))

  return (
    <div className="mx-auto max-w-[1400px] space-y-3 px-4 py-3">
      <div className="flex flex-wrap items-center gap-3 rounded-2xl bg-gradient-to-r from-brand-lavender via-brand-pink to-brand-yellow px-4 py-2.5 ring-1 ring-violet-200">
        <Hand className="h-7 w-7 text-brand-purple" aria-hidden />
        <p className="text-lg font-bold text-brand-navy">Let your hands do the talking!</p>
        <p className="text-base text-slate-800">Start your camera, show a sign and turn it into words.</p>
      </div>

      <div className="grid gap-3 lg:grid-cols-[3fr_2fr]">
        <CameraPanel cam={cam} result={rec.result} showLandmarks={showLandmarks} setShowLandmarks={setShowLandmarks}
          mirror={mirror} setMirror={setMirror} status={status} frameConsent={frameConsent}
          onFrameConsentChange={changeFrameConsent} />
        <RecognitionPanel current={current} text={text} setText={setText} history={history} speech={speech}
          onUndo={() => setText((t) => undoLastWord(t, knownNames))}
          onClear={() => { setText(''); setCurrent(null) }} />
      </div>

      <section aria-labelledby="signs-title">
        <h2 id="signs-title" className="mb-1.5 text-lg font-bold text-brand-navy">Signs I understand ({cards.length}) – tap one to learn it</h2>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
          {cards.map((c, i) => <GestureCard key={c.name} name={c.name} index={i} image={c.image} onOpen={() => onLearn(c.id)} />)}
        </div>
      </section>

      <DiagnosticsPanel cameraMode={cam.mode} cameraStatus={cam.status} socketStatus={rec.socketStatus} ready={rec.ready}
        result={rec.result} framesSent={rec.framesSent} lastError={rec.lastError} cameraError={cam.error}
        onReset={rec.resetBuffer} onReconnect={rec.reconnect} />
    </div>
  )
}
