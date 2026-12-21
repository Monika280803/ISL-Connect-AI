import { describe, expect, it } from 'vitest'
import { friendlyStatus } from '../components/StatusIndicator'
import type { RecognitionResult } from '../types'

const r = (o: Partial<RecognitionResult>) => ({ model_loaded: true, hands_detected: 1, ...o }) as RecognitionResult

describe('friendly status messages', () => {
  it('maps states to the simple messages', () => {
    expect(friendlyStatus('off', 'open', null, false, false)).toBe('camera_off')
    expect(friendlyStatus('starting', 'open', null, false, false)).toBe('starting')
    expect(friendlyStatus('error', 'open', null, false, false)).toBe('camera_unavailable')
    expect(friendlyStatus('ready', 'connecting', null, false, false)).toBe('connecting')
    expect(friendlyStatus('ready', 'closed', null, false, false)).toBe('disconnected')
    expect(friendlyStatus('ready', 'open', r({ hands_detected: 0 }), false, false)).toBe('looking')
    expect(friendlyStatus('ready', 'open', r({}), true, false)).toBe('recognized')
    expect(friendlyStatus('ready', 'open', r({}), false, true)).toBe('try_again')
    expect(friendlyStatus('ready', 'open', r({ model_loaded: false }), false, false)).toBe('model_missing')
    expect(friendlyStatus('ready', 'open', r({}), false, false)).toBe('ready')
  })
})
