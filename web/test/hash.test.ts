import { describe, expect, it } from 'vitest'

import { fireThreshold, fires, lowbias32 } from '../src/living-logo/hash'
import { fixtures } from './helpers'

describe('lowbias32', () => {
  const all = fixtures()

  it('has fixtures to compare against', () => {
    expect(all.length).toBeGreaterThan(0)
  })

  for (const { name, fixture } of all) {
    it(`matches the Python hash (${name})`, () => {
      for (const [input, expected] of fixture.hashSamples) {
        expect(lowbias32(input)).toBe(expected)
      }
    })
  }

  it('fires about half of the cells at rate 0.5', () => {
    const threshold = fireThreshold(0.5)
    let count = 0
    for (let y = 0; y < 72; y++) {
      for (let x = 0; x < 72; x++) count += fires(x, y, 3, 9, threshold) ? 1 : 0
    }
    expect(count / (72 * 72)).toBeGreaterThan(0.45)
    expect(count / (72 * 72)).toBeLessThan(0.55)
  })

  it('handles the extremes of the fire rate', () => {
    expect(fires(1, 2, 3, 4, fireThreshold(0))).toBe(false)
    expect(fires(1, 2, 3, 4, fireThreshold(1))).toBe(true)
  })
})
