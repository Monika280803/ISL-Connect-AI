import { useEffect, useRef } from 'react'
import { AlertTriangle, BookOpen, Hand, RotateCcw } from 'lucide-react'
import { CARD_COLORS } from '../components/GestureCard'
import { backendUrl } from '../services/api'
import type { GestureInfo } from '../types'

function SignCard({ g, index, highlight, onPractice }: { g: GestureInfo; index: number; highlight: boolean; onPractice: () => void }) {
  const ref = useRef<HTMLElement | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  useEffect(() => { if (highlight) ref.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }, [highlight])
  const replay = () => { const v = videoRef.current; if (v) { v.currentTime = 0; v.play().catch(() => undefined) } }
  return (
    <article ref={ref} id={`sign-${g.id}`} aria-labelledby={`sign-title-${g.id}`}
      className={`card scroll-mt-4 border-2 p-3 ${CARD_COLORS[index % CARD_COLORS.length]} ${highlight ? 'ring-4 ring-brand-purple' : ''}`}>
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h2 id={`sign-title-${g.id}`} className="text-2xl font-bold">{g.display_name}</h2>
        <span className="text-sm opacity-80">Dataset label: {g.official_label}</span>
        <button className="btn-primary ml-auto" onClick={onPractice}><Hand className="h-5 w-5" aria-hidden />Practice This Sign</button>
      </div>
      <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
        <div>
          {g.reference_video ? (
            <>
              <video ref={videoRef} src={backendUrl(g.reference_video)} controls playsInline muted preload="metadata"
                className="aspect-video w-full rounded-xl bg-black" aria-label={`Reference video for ${g.display_name}`} />
              <button className="btn-soft mt-2 py-1.5 text-sm" onClick={replay}><RotateCcw className="h-4 w-4" aria-hidden />Replay video</button>
            </>
          ) : (
            <p className="flex items-center gap-2 rounded-xl bg-white/70 p-3 text-sm"><AlertTriangle className="h-4 w-4" aria-hidden />Reference video not prepared yet (run ml.prepare_practice).</p>
          )}
        </div>
        <div className="space-y-2">
          {g.contact_sheet && (
            <figure>
              <img src={backendUrl(g.contact_sheet)} alt={`Six frames in order showing the ${g.display_name} sign from start to end`}
                className="w-full rounded-xl bg-white" />
              <figcaption className="text-xs opacity-80">Frames 1 → 6, left to right, top to bottom (from the reference video).</figcaption>
            </figure>
          )}
          {g.instructions.length > 0 && (
            <ol className="list-decimal space-y-0.5 pl-5 text-base">
              {g.instructions.map((s, i) => <li key={i}>{s}</li>)}
            </ol>
          )}
          {g.source && <p className="text-xs opacity-80">Source: {g.source}{g.reference_split ? ` · used in the ${g.reference_split} split` : ''}</p>}
        </div>
      </div>
    </article>
  )
}

export default function LearnSigns({ gestures, focusId, onPractice }: { gestures: GestureInfo[]; focusId?: string; onPractice: () => void }) {
  return (
    <div className="mx-auto max-w-[1400px] space-y-3 px-4 py-3">
      <div className="flex flex-wrap items-center gap-3 rounded-2xl bg-gradient-to-r from-brand-sky to-brand-lavender px-4 py-2.5 ring-1 ring-sky-200">
        <BookOpen className="h-7 w-7 text-brand-indigo" aria-hidden />
        <p className="text-lg font-bold text-brand-navy">Learn the signs</p>
        <p className="text-base text-slate-800">Watch a real signer from the INCLUDE dataset, then practise in front of your camera.</p>
      </div>
      {gestures.length === 0 ? (
        <p className="card bg-white p-4">The sign list could not be loaded. Make sure the backend is running (see Help).</p>
      ) : gestures.map((g, i) => (
        <SignCard key={g.id} g={g} index={i} highlight={g.id === focusId} onPractice={onPractice} />
      ))}
    </div>
  )
}
