// A plain TypeScript version of one NCA step, for tests. It follows
// nca/model.py line by line and uses the same hash mask as the shader, so its
// output can be compared with the PyTorch fixtures and with the GPU.

import { fireThreshold, fires } from '../living-logo/hash'
import type { Cell, GridSize, NcaWeights } from '../living-logo/weights'

/** Channel-major state: index (channel * height + y) * width + x. */
export type State = Float32Array

export function seedState(w: NcaWeights, grid: GridSize, seed: Cell): State {
  const plane = grid.width * grid.height
  const state = new Float32Array(w.channels * plane)
  const at = seed.y * grid.width + seed.x
  for (let c = 3; c < w.channels; c++) state[c * plane + at] = 1
  return state
}

export function stepCpu(
  x: State,
  w: NcaWeights,
  grid: GridSize,
  step: number,
  hashSeed: number
): State {
  const { width, height } = grid
  const { channels, hidden } = w
  const plane = width * height
  const inputs = 3 * channels
  const threshold = fireThreshold(w.fireRate)
  const value = (arr: State, c: number, yy: number, xx: number) =>
    yy < 0 || xx < 0 || yy >= height || xx >= width
      ? 0
      : arr[c * plane + yy * width + xx]

  // Update: x + dx on the cells the hash picks.
  const updated = new Float32Array(x)
  const p = new Float64Array(inputs)
  const h = new Float64Array(hidden)
  for (let y = 0; y < height; y++) {
    for (let xx = 0; xx < width; xx++) {
      if (!fires(xx, y, step, hashSeed, threshold)) continue
      for (let c = 0; c < channels; c++) {
        const a = value(x, c, y - 1, xx - 1)
        const b = value(x, c, y - 1, xx)
        const d = value(x, c, y - 1, xx + 1)
        const e = value(x, c, y, xx - 1)
        const f = value(x, c, y, xx + 1)
        const g = value(x, c, y + 1, xx - 1)
        const hh = value(x, c, y + 1, xx)
        const i = value(x, c, y + 1, xx + 1)
        p[c] = value(x, c, y, xx)
        p[channels + c] = (d + 2 * f + i - (a + 2 * e + g)) / 8
        p[2 * channels + c] = (g + 2 * hh + i - (a + 2 * b + d)) / 8
      }
      for (let u = 0; u < hidden; u++) {
        let v = w.b1[u]
        for (let j = 0; j < inputs; j++) v += w.w1[u * inputs + j] * p[j]
        h[u] = v > 0 ? v : 0
      }
      for (let c = 0; c < channels; c++) {
        let dx = 0
        for (let u = 0; u < hidden; u++) dx += w.w2[c * hidden + u] * h[u]
        updated[c * plane + y * width + xx] += dx
      }
    }
  }

  // Mask: keep cells with a living neighbour both before and after.
  const alpha = 3 * plane
  const maxAlpha = (arr: State, y: number, xx: number) => {
    let m = -Infinity
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy
        const xn = xx + dx
        if (yy >= 0 && xn >= 0 && yy < height && xn < width) {
          m = Math.max(m, arr[alpha + yy * width + xn])
        }
      }
    }
    return m
  }
  const out = new Float32Array(x.length)
  for (let y = 0; y < height; y++) {
    for (let xx = 0; xx < width; xx++) {
      const keep =
        maxAlpha(x, y, xx) > w.aliveThreshold &&
        maxAlpha(updated, y, xx) > w.aliveThreshold
      if (!keep) continue
      for (let c = 0; c < channels; c++) {
        const k = c * plane + y * width + xx
        out[k] = updated[k]
      }
    }
  }
  return out
}

/** Run from the seed and keep the states after the listed step counts. */
export function rollout(
  w: NcaWeights,
  grid: GridSize,
  seed: Cell,
  hashSeed: number,
  record: number[]
): Map<number, State> {
  const states = new Map<number, State>()
  let x = seedState(w, grid, seed)
  const last = Math.max(...record)
  for (let t = 0; t < last; t++) {
    x = stepCpu(x, w, grid, t, hashSeed)
    if (record.includes(t + 1)) states.set(t + 1, x)
  }
  return states
}

export type Difference = {
  maxAbs: number
  meanAbs: number
  /** Cells alive (alpha > threshold) in one state but not the other. */
  aliveMismatch: number
}

export function compareStates(
  a: State,
  b: State,
  grid: GridSize,
  aliveThreshold: number
): Difference {
  let maxAbs = 0
  let sum = 0
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i])
    if (d > maxAbs || Number.isNaN(d)) maxAbs = Number.isNaN(d) ? Infinity : d
    sum += d
  }
  const plane = grid.width * grid.height
  let aliveMismatch = 0
  for (let i = 0; i < plane; i++) {
    const alive = (s: State) => s[3 * plane + i] > aliveThreshold
    if (alive(a) !== alive(b)) aliveMismatch++
  }
  return { maxAbs, meanAbs: sum / a.length, aliveMismatch }
}
