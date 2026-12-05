// Check the WebGL runtime against the PyTorch fixtures in a real browser.
//
//   npm run parity                 Edge, GPU first, software WebGL if needed
//   npm run parity -- --chrome     use installed Chrome instead
//   npm run parity -- --software   force SwiftShader (software WebGL)
//   npm run parity -- --headed     show the browser window
//
// Uses the browser already installed on the machine (playwright-core never
// downloads one). Exits with code 1 if any state differs from PyTorch.

import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import { createServer } from 'vite'

const args = new Set(process.argv.slice(2))
const channel = args.has('--chrome') ? 'chrome' : 'msedge'
const headless = !args.has('--headed')
const root = fileURLToPath(new URL('..', import.meta.url))

const HARDWARE = ['--enable-gpu', '--ignore-gpu-blocklist']
const SOFTWARE = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']

async function runIn(baseUrl, flags) {
  const browser = await chromium.launch({ channel, headless, args: flags })
  try {
    const page = await browser.newPage()
    page.on('pageerror', (error) => console.error(`[page] ${error.message}`))
    page.on('console', (message) => {
      if (message.type() === 'error') console.error(`[page] ${message.text()}`)
    })
    await page.goto(new URL('parity.html', baseUrl).href)
    await page.waitForFunction(() => window.__parity?.done === true, null, {
      timeout: 120_000,
    })
    return await page.evaluate(() => window.__parity)
  } finally {
    await browser.close()
  }
}

function print(report, mode) {
  console.log(
    `\n${mode}: ${report.renderer || 'no renderer'} (${report.precision || '?'})`
  )
  if (report.error) console.log(`  error: ${report.error}`)
  for (const r of report.rows) {
    console.log(
      `  ${r.ok ? 'ok  ' : 'FAIL'} ${r.fixture.padEnd(24)} step ${String(r.step).padStart(3)}` +
        `  max ${r.maxAbs.toExponential(2)}  mean ${r.meanAbs.toExponential(2)}` +
        `  alive mismatch ${r.aliveMismatch}`
    )
  }
  if (report.millisPerStep !== null) {
    console.log(`  speed: ${report.millisPerStep.toFixed(3)} ms per step`)
  }
  if (report.half) {
    const h = report.half
    console.log(
      `  float16 vs float32 after ${h.steps} steps: ${h.aliveMismatch} of ` +
        `${h.aliveCells} alive cells differ, max RGBA difference ` +
        `${h.maxAbsRgba.toFixed(4)} (information only)`
    )
  }
}

const server = await createServer({
  root,
  logLevel: 'error',
  server: { port: 0, strictPort: false },
})
await server.listen()
const baseUrl = server.resolvedUrls?.local[0]
if (!baseUrl) throw new Error('Vite did not report a URL')

let ok = false
try {
  const modes = args.has('--software')
    ? [['software', SOFTWARE]]
    : [
        ['hardware', HARDWARE],
        ['software', SOFTWARE],
      ]
  for (const [mode, flags] of modes) {
    const report = await runIn(baseUrl, flags)
    print(report, mode)
    const unsupported = /WebGL2 is not available|float textures/.test(
      report.error ?? ''
    )
    if (!unsupported) {
      ok = report.ok
      break
    }
    console.log('  WebGL2 unavailable here; trying the next mode')
  }
} finally {
  await server.close()
}
console.log(ok ? '\nPASS' : '\nFAIL')
process.exitCode = ok ? 0 : 1
