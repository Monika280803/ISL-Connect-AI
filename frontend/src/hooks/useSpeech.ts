/**
 * Speech output with the browser Speech Synthesis API (primary) and an optional offline
 * fallback that asks the local backend to speak with pyttsx3 (Windows voices).
 * Speech never blocks the camera or recognition (it is asynchronous in the browser).
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../services/api'

export type SpeechEngine = 'browser' | 'offline'

const STORE_KEY = 'isl-speech-settings'

interface Settings { rate: number; volume: number; voiceURI: string; autoSpeak: boolean; muted: boolean; engine: SpeechEngine }

function loadSettings(): Settings {
  const d: Settings = { rate: 0.95, volume: 1, voiceURI: '', autoSpeak: false, muted: false, engine: 'browser' }
  try { return { ...d, ...JSON.parse(localStorage.getItem(STORE_KEY) || '{}') } } catch { return d }
}

export function useSpeech() {
  const supported = typeof window !== 'undefined' && 'speechSynthesis' in window
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([])
  const [settings, setSettings] = useState<Settings>(loadSettings)
  const [speaking, setSpeaking] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [lastSpoken, setLastSpoken] = useState('')
  const settingsRef = useRef(settings)
  settingsRef.current = settings

  useEffect(() => { localStorage.setItem(STORE_KEY, JSON.stringify(settings)) }, [settings])

  useEffect(() => {
    if (!supported) return
    const load = () => setVoices(window.speechSynthesis.getVoices())
    load()
    window.speechSynthesis.addEventListener?.('voiceschanged', load)
    return () => { window.speechSynthesis.removeEventListener?.('voiceschanged', load); window.speechSynthesis.cancel() }
  }, [supported])

  const update = useCallback((patch: Partial<Settings>) => setSettings((s) => ({ ...s, ...patch })), [])

  const speak = useCallback((text: string): boolean => {
    const s = settingsRef.current
    const t = text.trim()
    if (!t) { setError('There are no words to speak yet.'); return false }
    if (s.muted) { setError('Sound is muted. Turn off Mute to hear speech.'); return false }
    setError(null)
    setLastSpoken(t)
    if (s.engine === 'offline') {
      api.speakOffline(t, Math.round(s.rate * 175)).catch((e) => setError(`Computer speech failed: ${e.message}`))
      return true
    }
    if (!supported) { setError('This browser has no speech support. Try Edge/Chrome or computer speech.'); return false }
    const synth = window.speechSynthesis
    synth.cancel() // never queue up repeated speech
    const u = new SpeechSynthesisUtterance(t)
    const voice = window.speechSynthesis.getVoices().find((v) => v.voiceURI === s.voiceURI)
    if (voice) { u.voice = voice; u.lang = voice.lang } else u.lang = 'en-IN'
    u.rate = s.rate
    u.volume = s.volume
    u.onstart = () => setSpeaking(true)
    u.onend = () => setSpeaking(false)
    u.onerror = (ev) => {
      setSpeaking(false)
      if (ev.error === 'interrupted' || ev.error === 'canceled') return
      setError(ev.error === 'not-allowed'
        ? 'The browser blocked speech until you click on the page. Press Speak Aloud once.'
        : `Speech error: ${ev.error}`)
    }
    synth.speak(u)
    return true
  }, [supported])

  const stop = useCallback(() => { if (supported) window.speechSynthesis.cancel(); setSpeaking(false) }, [supported])
  const replay = useCallback(() => (lastSpoken ? speak(lastSpoken) : false), [lastSpoken, speak])

  return { supported, voices, settings, update, speak, stop, replay, speaking, error, lastSpoken }
}
