import { describe, expect, it } from 'vitest'
import { coverTransform } from '../lib/overlay'

describe('overlay mapping (object-fit: cover)', () => {
  it('maps corners correctly when the box is wider than the video', () => {
    const map = coverTransform(640, 480, 800, 450)   // video 4:3 in a 16:9 box -> cropped top/bottom
    expect(map(0, 0)[0]).toBeCloseTo(0)
    expect(map(1, 0)[0]).toBeCloseTo(800)
    expect(map(0.5, 0.5)[1]).toBeCloseTo(225)
    expect(map(0, 0)[1]).toBeCloseTo(-75)
  })
  it('is identity-scaled for equal aspect ratios', () => {
    const map = coverTransform(640, 480, 320, 240)
    expect(map(0.25, 0.75)).toEqual([80, 180])
  })
})
