// The update mask: which cells change at each step.
//
// Training uses ordinary random masks. Here, in the shader, in the CPU reference
// and in the parity fixtures the mask comes from this stateless hash instead, so
// all of them pick exactly the same cells at every step. It mirrors
// nca/hashmask.py; a cell (x, y) fires at step t when
//
//   h = lowbias32(x ^ lowbias32(y ^ lowbias32(t ^ seed)))
//   (h >>> 8) < round(fireRate * 2^24)

/** Chris Wellons' lowbias32 integer hash, on unsigned 32-bit values. */
export function lowbias32(value: number): number {
  let x = value >>> 0
  x ^= x >>> 16
  x = Math.imul(x, 0x7feb352d)
  x ^= x >>> 15
  x = Math.imul(x, 0x846ca68b)
  x ^= x >>> 16
  return x >>> 0
}

/** Threshold on the top 24 bits of the hash. */
export function fireThreshold(fireRate: number): number {
  return Math.round(fireRate * 2 ** 24)
}

/** Whether cell (x, y) updates at `step`. */
export function fires(
  x: number,
  y: number,
  step: number,
  seed: number,
  threshold: number
): boolean {
  const s = lowbias32((step ^ seed) >>> 0)
  return lowbias32(x ^ lowbias32(y ^ s)) >>> 8 < threshold
}

/** The same hash in GLSL ES 3.00, for the update shader. */
export const LOWBIAS32_GLSL = /* glsl */ `
uint lowbias32(uint x) {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}
`
