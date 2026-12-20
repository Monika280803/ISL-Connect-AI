import { useState } from 'react'
import { Check, ClipboardCopy, Download, Eraser, History, MessageSquareText, Undo2 } from 'lucide-react'
import { downloadText } from '../lib/text'
import type { HistoryEntry } from '../types'
import type { useSpeech } from '../hooks/useSpeech'
import SpeechControls from './SpeechControls'

interface Props {
  current: string | null
  text: string
  setText: (t: string) => void
  onUndo: () => void
  onClear: () => void
  history: HistoryEntry[]
  speech: ReturnType<typeof useSpeech>
}

export default function RecognitionPanel({ current, text, setText, onUndo, onClear, history, speech }: Props) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      setCopied(false)
    }
  }
  return (
    <section aria-labelledby="words-title" className="card flex flex-col gap-2.5 border-emerald-200 bg-emerald-50 p-3">
      <h2 id="words-title" className="flex items-center gap-2 text-xl font-bold text-brand-navy">
        <MessageSquareText className="h-6 w-6 text-brand-emerald" aria-hidden />Your Words
      </h2>

      <div className="rounded-xl bg-white p-3 text-center ring-1 ring-emerald-200">
        <p className="text-sm font-semibold uppercase tracking-wide text-emerald-800">Latest sign</p>
        <p aria-live="assertive" className="min-h-[3rem] text-4xl font-extrabold text-brand-emerald">
          {current ?? <span className="text-2xl font-semibold text-slate-500">—</span>}
        </p>
      </div>

      <label htmlFor="words" className="sr-only">Recognized words (you can edit them)</label>
      <textarea id="words" value={text} onChange={(e) => setText(e.target.value)} rows={3}
        placeholder="Recognized words will appear here. You can also type or edit."
        className="w-full resize-none rounded-xl border border-emerald-300 bg-white p-3 text-2xl font-semibold leading-snug text-brand-text placeholder:text-base placeholder:font-normal placeholder:text-slate-500" />

      <div className="grid grid-cols-4 gap-2">
        <button className="btn-soft px-2" onClick={copy} disabled={!text}>
          {copied ? <Check className="h-5 w-5 text-emerald-700" aria-hidden /> : <ClipboardCopy className="h-5 w-5" aria-hidden />}
          {copied ? 'Copied' : 'Copy'}
        </button>
        <button className="btn-soft px-2" onClick={onUndo} disabled={!text}><Undo2 className="h-5 w-5" aria-hidden />Undo</button>
        <button className="btn-soft px-2" onClick={onClear} disabled={!text}><Eraser className="h-5 w-5" aria-hidden />Clear</button>
        <button className="btn-soft px-2" onClick={() => downloadText(text)} disabled={!text}><Download className="h-5 w-5" aria-hidden />Save</button>
      </div>

      <SpeechControls speech={speech} text={text} />

      <details className="rounded-xl bg-white/70 px-3 py-1">
        <summary className="flex cursor-pointer items-center gap-2 py-1 text-sm font-semibold text-slate-800">
          <History className="h-4 w-4" aria-hidden />Recognition history ({history.length})
        </summary>
        {history.length === 0 ? <p className="pb-2 text-sm text-slate-600">No signs recognized yet.</p> : (
          <ol className="max-h-32 space-y-0.5 overflow-auto pb-2 text-sm">
            {[...history].reverse().map((h, i) => (
              <li key={`${h.time}-${i}`} className="flex justify-between">
                <span className="font-semibold">{h.word}</span>
                <span className="text-slate-600">{new Date(h.time).toLocaleTimeString()}</span>
              </li>
            ))}
          </ol>
        )}
      </details>
    </section>
  )
}
