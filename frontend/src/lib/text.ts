// Pure helpers for the communication text (unit-tested in text.test.ts).

/** Remove numeric dataset prefixes such as "48. Hello" -> "Hello". */
export function cleanLabel(label: string): string {
  return label.replace(/^\s*\d+\s*[.)_-]?\s*/, '').trim()
}

export function appendWord(text: string, word: string): string {
  const w = cleanLabel(word)
  if (!w) return text
  const t = text.replace(/\s+$/, '')
  return t ? `${t} ${w}` : w
}

/** Removes the last word; multi-word signs (e.g. "Good Morning") are removed as one unit when known. */
export function undoLastWord(text: string, knownPhrases: string[] = []): string {
  const t = text.replace(/\s+$/, '')
  if (!t) return ''
  const phrases = [...knownPhrases].sort((a, b) => b.length - a.length)
  for (const p of phrases) {
    if (p.includes(' ') && t.toLowerCase().endsWith(p.toLowerCase())) {
      const before = t.slice(0, t.length - p.length)
      if (before === '' || /\s$/.test(before)) return before.replace(/\s+$/, '')
    }
  }
  const idx = t.lastIndexOf(' ')
  return idx === -1 ? '' : t.slice(0, idx).replace(/\s+$/, '')
}

export function downloadText(text: string, filename = 'isl-connect-words.txt') {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

export const REASON_TEXT: Record<string, string> = {
  buffer_filling: 'Collecting enough frames for a full sign window',
  no_hands: 'Hands visible in too few recent frames',
  low_confidence: 'Top prediction is below the confidence threshold',
  unstable: 'Prediction has not stayed the same long enough',
  holding_same_sign: 'Same sign still held - lower your hands or change sign to repeat it',
  cooldown: 'A word was accepted moments ago',
  not_due: 'Model not run on this frame (inference rate limit)',
  model_not_loaded: 'The trained model is not loaded on the backend',
  error: 'An error occurred - see Latest error',
}
