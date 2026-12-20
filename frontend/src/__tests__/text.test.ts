import { describe, expect, it } from 'vitest'
import { appendWord, cleanLabel, undoLastWord } from '../lib/text'

describe('text helpers', () => {
  it('removes numeric dataset prefixes', () => {
    expect(cleanLabel('48. Hello')).toBe('Hello')
    expect(cleanLabel('51. Good Morning')).toBe('Good Morning')
    expect(cleanLabel('Thank You')).toBe('Thank You')
  })
  it('appends words with single spaces', () => {
    expect(appendWord('', 'Hello')).toBe('Hello')
    expect(appendWord('Hello  ', '55. Thank you')).toBe('Hello Thank you')
    expect(appendWord('Hello', '  ')).toBe('Hello')
  })
  it('undo removes multi-word signs as one unit', () => {
    const known = ['Hello', 'Good Morning', 'Thank You']
    expect(undoLastWord('Hello Good Morning', known)).toBe('Hello')
    expect(undoLastWord('Hello Thank You', known)).toBe('Hello')
    expect(undoLastWord('Hello', known)).toBe('')
    expect(undoLastWord('my Morning', known)).toBe('my')
    expect(undoLastWord('', known)).toBe('')
  })
})
