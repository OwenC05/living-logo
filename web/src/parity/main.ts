// Runs every fixture on the GPU and compares the states with PyTorch's.
// scripts/parity.mjs opens this page headless and reads window.__parity.

import { LivingLogoRuntime } from '../living-logo/runtime'
import { loadWeights } from '../living-logo/weights'
import { compareStates } from '../reference/cpu'
import { fixtureState, parseFixture } from '../reference/fixtures'

/** float32 on the GPU should agree with PyTorch to rounding. */
const TOLERANCE = 1e-3

type Row = {
  fixture: string
  step: number
  maxAbs: number
  meanAbs: number
  aliveMismatch: number
  ok: boolean
}

export type ParityReport = {
  done: boolean
  ok: boolean
  renderer: string
  precision: string
  millisPerStep: number | null
  /** How far a float16 run drifts from float32 (information only). */
  half: {
    steps: number
    aliveCells: number
    aliveMismatch: number
    maxAbsRgba: number
  } | null
  rows: Row[]
  error: string | null
}

declare global {
  interface Window {
    __parity?: ParityReport
  }
}

async function json(url: string): Promise<unknown> {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`)
  return response.json()
}

function rendererName(gl: WebGL2RenderingContext): string {
  const info = gl.getExtension('WEBGL_debug_renderer_info')
  return String(
    gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER)
  )
}

/** Time a burst of steps; readPixels waits for the GPU to finish. */
function timeSteps(runtime: LivingLogoRuntime, steps: number): number {
  runtime.readState()
  const start = performance.now()
  runtime.step(steps)
  runtime.readState()
  return (performance.now() - start) / steps
}

async function run(): Promise<ParityReport> {
  const report: ParityReport = {
    done: false,
    ok: false,
    renderer: '',
    precision: '',
    millisPerStep: null,
    half: null,
    rows: [],
    error: null,
  }
  const names = (await json('/fixtures/index.json')) as string[]
  for (const name of names) {
    const fixture = parseFixture(await json(`/fixtures/${name}`))
    const weights = await loadWeights(fixture.weightsUrl)
    const canvas = document.createElement('canvas')
    const runtime = new LivingLogoRuntime(canvas, weights, {
      grid: fixture.grid,
      seed: fixture.seed,
      hashSeed: fixture.hashSeed,
      interactive: false,
    })
    report.renderer = rendererName(runtime.gl)
    report.precision = runtime.precision
    const steps = fixture.states.map((s) => s.step).sort((a, b) => a - b)
    for (const step of steps) {
      runtime.step(step - runtime.steps)
      const diff = compareStates(
        runtime.readState(),
        fixtureState(fixture, step),
        fixture.grid,
        weights.aliveThreshold
      )
      report.rows.push({
        fixture: name,
        step,
        ...diff,
        ok: diff.aliveMismatch === 0 && diff.maxAbs < TOLERANCE,
      })
    }
    runtime.dispose()
  }

  // Speed on the model's own grid, preferring a trained model to the random one.
  const timed = names.find((n) => !n.includes('random')) ?? names.at(-1)
  if (timed) {
    const fixture = parseFixture(await json(`/fixtures/${timed}`))
    const weights = await loadWeights(fixture.weightsUrl)
    const runtime = new LivingLogoRuntime(
      document.createElement('canvas'),
      weights,
      { interactive: false }
    )
    // Time the steady state: a fully grown logo, not the first few steps.
    runtime.step(300)
    report.millisPerStep = timeSteps(runtime, 300)
    runtime.dispose()

    // Phones without float32 render targets get float16; see how it holds up.
    const steps = 500
    const states = (['auto', 'float16'] as const).map((precision) => {
      const r = new LivingLogoRuntime(
        document.createElement('canvas'),
        weights,
        { interactive: false, hashSeed: 1, precision }
      )
      r.step(steps)
      const state = r.readState()
      r.dispose()
      return state
    })
    const plane = weights.grid.width * weights.grid.height
    const diff = compareStates(
      states[0],
      states[1],
      weights.grid,
      weights.aliveThreshold
    )
    let maxAbsRgba = 0
    let aliveCells = 0
    for (let i = 0; i < 4 * plane; i++) {
      maxAbsRgba = Math.max(maxAbsRgba, Math.abs(states[0][i] - states[1][i]))
    }
    for (let i = 0; i < plane; i++) {
      if (states[0][3 * plane + i] > weights.aliveThreshold) aliveCells++
    }
    report.half = {
      steps,
      aliveCells,
      aliveMismatch: diff.aliveMismatch,
      maxAbsRgba,
    }
  }

  report.ok = report.rows.length > 0 && report.rows.every((r) => r.ok)
  return report
}

function show(report: ParityReport): void {
  const status = document.getElementById('status')!
  status.textContent = report.error
    ? `Error: ${report.error}`
    : `${report.ok ? 'PASS' : 'FAIL'} on ${report.renderer} (${report.precision})` +
      (report.millisPerStep === null
        ? ''
        : `, ${report.millisPerStep.toFixed(3)} ms per step`)
  status.className = report.ok ? '' : 'fail'
  const rows = report.rows
    .map(
      (r) =>
        `<tr class="${r.ok ? '' : 'fail'}"><td>${r.fixture}</td><td>${r.step}</td>` +
        `<td>${r.maxAbs.toExponential(2)}</td><td>${r.meanAbs.toExponential(2)}</td>` +
        `<td>${r.aliveMismatch}</td><td>${r.ok ? 'ok' : 'FAIL'}</td></tr>`
    )
    .join('')
  document.getElementById('results')!.innerHTML =
    '<table><tr><th>fixture</th><th>step</th><th>max |diff|</th>' +
    `<th>mean |diff|</th><th>alive mismatch</th><th></th></tr>${rows}</table>`
}

run()
  .catch((error: unknown): ParityReport => ({
    done: false,
    ok: false,
    renderer: '',
    precision: '',
    millisPerStep: null,
    half: null,
    rows: [],
    error: error instanceof Error ? error.message : String(error),
  }))
  .then((report) => {
    report.done = true
    window.__parity = report
    show(report)
  })
