import { Pause, Repeat, Settings2, Volume2, VolumeX } from 'lucide-react'
import type { useSpeech } from '../hooks/useSpeech'

type Speech = ReturnType<typeof useSpeech>

export default function SpeechControls({ speech, text }: { speech: Speech; text: string }) {
  const s = speech.settings
  const englishVoices = speech.voices.filter((v) => v.lang.toLowerCase().startsWith('en'))
  const voiceList = englishVoices.length ? englishVoices : speech.voices
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-2">
        <button className="btn-green flex-1 py-3 text-lg" onClick={() => speech.speak(text)} disabled={!text.trim()}>
          <Volume2 className="h-6 w-6" aria-hidden />Speak Aloud
        </button>
        <button className="btn-soft" onClick={speech.replay} disabled={!speech.lastSpoken}>
          <Repeat className="h-5 w-5" aria-hidden />Replay
        </button>
        <button className="btn-soft" onClick={speech.stop} disabled={!speech.speaking}>
          <Pause className="h-5 w-5" aria-hidden />Stop
        </button>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <label className="flex cursor-pointer items-center gap-2 rounded-xl bg-white px-3 py-2 font-semibold text-emerald-900 ring-1 ring-emerald-300">
          <input type="checkbox" className="h-5 w-5 accent-emerald-700" checked={s.autoSpeak}
            onChange={(e) => speech.update({ autoSpeak: e.target.checked })} />
          Auto Speak new signs
        </label>
        <button className={s.muted ? 'btn-danger' : 'btn-soft'} aria-pressed={s.muted}
          onClick={() => { if (!s.muted) speech.stop(); speech.update({ muted: !s.muted }) }}>
          {s.muted ? <VolumeX className="h-5 w-5" aria-hidden /> : <Volume2 className="h-5 w-5" aria-hidden />}
          {s.muted ? 'Muted' : 'Mute'}
        </button>
      </div>
      {speech.error && <p role="alert" className="rounded-lg bg-red-50 px-3 py-1.5 text-sm font-medium text-red-800">{speech.error}</p>}
      <details className="rounded-xl bg-white/70 px-3 py-1">
        <summary className="flex cursor-pointer items-center gap-2 py-1 text-sm font-semibold text-slate-800">
          <Settings2 className="h-4 w-4" aria-hidden />Speech settings
        </summary>
        <div className="grid gap-2 pb-2 text-sm">
          <label className="font-medium">Voice
            <select className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-2" value={s.voiceURI}
              disabled={s.engine !== 'browser'} onChange={(e) => speech.update({ voiceURI: e.target.value })}>
              <option value="">Default voice</option>
              {voiceList.map((v) => <option key={v.voiceURI} value={v.voiceURI}>{v.name} ({v.lang}){v.localService ? ' – on this computer' : ' – online'}</option>)}
            </select>
          </label>
          <label className="font-medium">Speed: {s.rate.toFixed(2)}
            <input type="range" min={0.5} max={1.5} step={0.05} value={s.rate} className="w-full accent-emerald-700"
              onChange={(e) => speech.update({ rate: Number(e.target.value) })} />
          </label>
          <label className="font-medium">Volume: {Math.round(s.volume * 100)}%
            <input type="range" min={0} max={1} step={0.05} value={s.volume} className="w-full accent-emerald-700"
              disabled={s.engine !== 'browser'} onChange={(e) => speech.update({ volume: Number(e.target.value) })} />
          </label>
          <label className="font-medium">Speech engine
            <select className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-2" value={s.engine}
              onChange={(e) => speech.update({ engine: e.target.value as 'browser' | 'offline' })}>
              <option value="browser">Browser voice (recommended)</option>
              <option value="offline">Computer speech, offline (pyttsx3 fallback)</option>
            </select>
          </label>
          <button className="btn-soft justify-self-start text-sm" onClick={() => speech.speak('Hello. Speech is working.')}>
            <Volume2 className="h-4 w-4" aria-hidden />Test speech
          </button>
        </div>
      </details>
    </div>
  )
}
