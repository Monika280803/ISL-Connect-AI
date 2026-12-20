/** Speech state management with a MOCKED speechSynthesis (audio output must be checked manually). */
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../services/api'
import { useSpeech } from '../hooks/useSpeech'

vi.mock('../services/api', () => ({ api: { speakOffline: vi.fn() } }))

let spoken: any[] = []
beforeEach(() => {
  spoken = []; localStorage.clear()
  vi.mocked(api.speakOffline).mockReset()
  ;(window as any).speechSynthesis = {
    speak: vi.fn((u: any) => { spoken.push(u); u.onstart?.(); }), cancel: vi.fn(), getVoices: () => [],
    addEventListener: vi.fn(), removeEventListener: vi.fn(),
  }
  ;(globalThis as any).SpeechSynthesisUtterance = class { text: string; rate = 1; volume = 1; lang = ''; voice = null; onstart?: () => void; onend?: () => void; onerror?: (e: any) => void; constructor(t: string) { this.text = t } }
})

describe('useSpeech', () => {
  it('speaks a known test string with chosen rate/volume, cancelling earlier speech first', () => {
    const { result } = renderHook(() => useSpeech())
    act(() => { result.current.update({ rate: 1.2, volume: 0.5 }) })
    act(() => { result.current.speak('Hello. Speech is working.') })
    expect(window.speechSynthesis.cancel).toHaveBeenCalled()
    expect(spoken[0].text).toBe('Hello. Speech is working.')
    expect(spoken[0].rate).toBe(1.2)
    expect(spoken[0].volume).toBe(0.5)
    expect(result.current.speaking).toBe(true)
    act(() => { spoken[0].onend() })
    expect(result.current.speaking).toBe(false)
  })
  it('mute blocks speech and empty text is refused', () => {
    const { result } = renderHook(() => useSpeech())
    act(() => { result.current.update({ muted: true }) })
    act(() => { result.current.speak('Hello') })
    expect(spoken).toHaveLength(0)
    expect(result.current.error).toMatch(/muted/i)
    act(() => { result.current.update({ muted: false }) })
    act(() => { result.current.speak('   ') })
    expect(spoken).toHaveLength(0)
  })
  it('replay repeats the last spoken text; not-allowed error explains the click requirement', () => {
    const { result } = renderHook(() => useSpeech())
    act(() => { result.current.speak('Thank You') })
    act(() => { result.current.replay() })
    expect(spoken.map((u) => u.text)).toEqual(['Thank You', 'Thank You'])
    act(() => { spoken[1].onerror({ error: 'not-allowed' }) })
    expect(result.current.error).toMatch(/click/)
  })

  it('surfaces a clear message when offline speech is unavailable', async () => {
    vi.mocked(api.speakOffline).mockRejectedValueOnce(new Error('503 offline speech not available'))
    const { result } = renderHook(() => useSpeech())
    act(() => { result.current.update({ engine: 'offline' }) })
    act(() => { result.current.speak('Hello') })
    await waitFor(() => expect(result.current.error).toMatch(/Computer speech failed: 503/))
  })
})
