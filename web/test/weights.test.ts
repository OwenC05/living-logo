import { describe, expect, it } from 'vitest'

import { packWeights, parseWeights } from '../src/living-logo/weights'
import { weightsAt } from './helpers'

describe('weights', () => {
  const w = weightsAt('/fixtures/random-weights.json')

  it('decodes every array at its full size', () => {
    expect(w.channels).toBe(16)
    expect(w.hidden).toBe(128)
    expect(w.w1).toHaveLength(128 * 48)
    expect(w.b1).toHaveLength(128)
    expect(w.w2).toHaveLength(16 * 128)
    expect(w.w2.some((v) => v !== 0)).toBe(true)
  })

  it('packs one texture row per hidden unit', () => {
    const { data, width, height } = packWeights(w)
    expect(width).toBe(17)
    expect(height).toBe(128)
    const texel = (x: number, y: number, q: number) =>
      data[(y * width + x) * 4 + q]
    for (const unit of [0, 1, 77, 127]) {
      for (const input of [0, 5, 16, 47]) {
        expect(texel(input >> 2, unit, input & 3)).toBe(w.w1[unit * 48 + input])
      }
      expect(texel(12, unit, 0)).toBe(w.b1[unit])
      for (const channel of [0, 3, 4, 15]) {
        expect(texel(13 + (channel >> 2), unit, channel & 3)).toBe(
          w.w2[channel * 128 + unit]
        )
      }
    }
  })

  it('rejects other files', () => {
    expect(() => parseWeights({ format: 'something-else' })).toThrow()
    expect(() => parseWeights(null)).toThrow()
  })
})
