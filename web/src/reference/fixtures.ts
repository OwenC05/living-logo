// Parity fixtures written by `python -m nca.reference`.

import { decodeFloat32, type Cell, type GridSize } from '../living-logo/weights'

export type ParityFixture = {
  format: 'living-logo-parity'
  version: 1
  /** Where the browser can fetch the weights used for the rollout. */
  weightsUrl: string
  grid: GridSize
  seed: Cell
  hashSeed: number
  channels: number
  states: { step: number; data: string }[]
  /** [input, lowbias32(input)] pairs computed in Python. */
  hashSamples: [number, number][]
}

export function parseFixture(input: unknown): ParityFixture {
  const f = input as ParityFixture
  if (!f || f.format !== 'living-logo-parity' || f.version !== 1) {
    throw new Error('not a living-logo parity fixture')
  }
  return f
}

export function fixtureState(f: ParityFixture, step: number): Float32Array {
  const entry = f.states.find((s) => s.step === step)
  if (!entry) throw new Error(`fixture has no state for step ${step}`)
  const count = f.channels * f.grid.width * f.grid.height
  return decodeFloat32(entry.data, count, `state ${step}`)
}
