// Loading the network exported by `python -m nca.export`.

export const WEIGHTS_FORMAT = 'living-logo-nca'

export type GridSize = { width: number; height: number }
export type Cell = { x: number; y: number }

export type NcaWeights = {
  /** State channels per cell: RGBA plus hidden channels. A multiple of 4. */
  channels: number
  /** Units in the hidden layer. */
  hidden: number
  /** Fraction of cells that update at each step. */
  fireRate: number
  /** A cell stays alive while some neighbour's alpha is above this. */
  aliveThreshold: number
  /** The grid the model was trained on. */
  grid: GridSize
  /** Where the single seed cell goes; y counts rows from the top. */
  seed: Cell
  /** hidden × 3·channels, row-major; column = filter·channels + channel. */
  w1: Float32Array
  /** hidden */
  b1: Float32Array
  /** channels × hidden, row-major */
  w2: Float32Array
  meta: Record<string, unknown>
}

/** Decode base64 little-endian float32 data. */
export function decodeFloat32(
  base64: string,
  count: number,
  name = 'data'
): Float32Array {
  const binary = atob(base64)
  if (binary.length !== count * 4) {
    throw new Error(
      `${name}: expected ${count} floats, found ${binary.length / 4}`
    )
  }
  const view = new DataView(new ArrayBuffer(binary.length))
  for (let i = 0; i < binary.length; i++) view.setUint8(i, binary.charCodeAt(i))
  const out = new Float32Array(count)
  for (let i = 0; i < count; i++) out[i] = view.getFloat32(i * 4, true)
  return out
}

function field<T>(
  doc: Record<string, unknown>,
  key: string,
  check: (v: unknown) => v is T
): T {
  const value = doc[key]
  if (!check(value)) throw new Error(`weights: "${key}" is missing or invalid`)
  return value
}

const isNumber = (v: unknown): v is number =>
  typeof v === 'number' && Number.isFinite(v)
const isString = (v: unknown): v is string => typeof v === 'string'
const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null

/** Validate and decode a weights document. */
export function parseWeights(input: unknown): NcaWeights {
  if (!isObject(input) || input.format !== WEIGHTS_FORMAT) {
    throw new Error('not a living-logo weights file')
  }
  if (input.version !== 1) {
    throw new Error(`unsupported weights version ${String(input.version)}`)
  }
  const channels = field(input, 'channels', isNumber)
  const hidden = field(input, 'hidden', isNumber)
  if (channels < 4 || channels > 16 || channels % 4 !== 0) {
    throw new Error(`weights: ${channels} channels; expected 4, 8, 12 or 16`)
  }
  const grid = field(input, 'grid', isObject)
  const seed = field(input, 'seed', isObject)
  const meta = isObject(input.meta) ? input.meta : {}
  return {
    channels,
    hidden,
    fireRate: field(input, 'fireRate', isNumber),
    aliveThreshold: field(input, 'aliveThreshold', isNumber),
    grid: {
      width: field(grid, 'width', isNumber),
      height: field(grid, 'height', isNumber),
    },
    seed: { x: field(seed, 'x', isNumber), y: field(seed, 'y', isNumber) },
    w1: decodeFloat32(
      field(input, 'w1', isString),
      hidden * 3 * channels,
      'w1'
    ),
    b1: decodeFloat32(field(input, 'b1', isString), hidden, 'b1'),
    w2: decodeFloat32(field(input, 'w2', isString), channels * hidden, 'w2'),
    meta,
  }
}

export async function loadWeights(
  url: string,
  signal?: AbortSignal
): Promise<NcaWeights> {
  const response = await fetch(url, { signal })
  if (!response.ok) {
    throw new Error(`could not load ${url}: HTTP ${response.status}`)
  }
  return parseWeights(await response.json())
}

/**
 * Pack the network into one RGBA float texture with a row per hidden unit:
 *
 *   texels 0 .. 3C/4-1   the unit's input weights, four per texel, in the
 *                        order the shader builds its perception vector
 *   texel 3C/4           (bias, 0, 0, 0)
 *   next C/4 texels      the unit's output weights, one per state channel
 */
export function packWeights(w: NcaWeights): {
  data: Float32Array
  width: number
  height: number
} {
  const { channels: c, hidden: h } = w
  const inputs = 3 * c
  const width = inputs / 4 + 1 + c / 4
  const data = new Float32Array(width * h * 4)
  for (let unit = 0; unit < h; unit++) {
    const row = unit * width * 4
    for (let i = 0; i < inputs; i++) data[row + i] = w.w1[unit * inputs + i]
    data[row + inputs] = w.b1[unit]
    for (let ch = 0; ch < c; ch++) {
      data[row + inputs + 4 + ch] = w.w2[ch * h + unit]
    }
  }
  return { data, width, height: h }
}
