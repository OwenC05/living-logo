// Capture the demo in a real browser: the logo growing, a scratch, the repair.
//
//   npm run snapshot                       model oc, images in ../docs/snapshots
//   npm run snapshot -- --model oc --out some/folder --headed
//
// Writes one PNG per moment plus strip.png, all of them side by side.

import { mkdirSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { chromium } from 'playwright-core'
import { createServer } from 'vite'

const { values } = parseArgs({
  options: {
    model: { type: 'string', default: 'oc' },
    out: { type: 'string' },
    chrome: { type: 'boolean', default: false },
    headed: { type: 'boolean', default: false },
  },
})
const root = fileURLToPath(new URL('..', import.meta.url))
const out = resolve(values.out ?? join(root, '..', 'docs', 'snapshots'))
mkdirSync(out, { recursive: true })

const server = await createServer({
  root,
  logLevel: 'error',
  server: { port: 0, strictPort: false },
})
await server.listen()
const browser = await chromium.launch({
  channel: values.chrome ? 'chrome' : 'msedge',
  headless: !values.headed,
  args: ['--enable-gpu', '--ignore-gpu-blocklist'],
})

const shots = []
try {
  const page = await browser.newPage({ viewport: { width: 1000, height: 760 } })
  page.on('pageerror', (error) => console.error(`[page] ${error.message}`))
  const url = new URL(`?model=${values.model}`, server.resolvedUrls.local[0])
  await page.goto(url.href)
  const panel = page.locator('.panel.light')
  await page.waitForSelector('.panel.light [data-living-logo="live"] canvas', {
    timeout: 30_000,
  })
  const started = Date.now()
  const shoot = async (name) => {
    const path = join(out, `${name}.png`)
    await panel.screenshot({ path })
    shots.push({ name, path })
    console.log(`${((Date.now() - started) / 1000).toFixed(1)}s  ${path}`)
  }
  const at = async (seconds) => {
    const wait = started + seconds * 1000 - Date.now()
    if (wait > 0) await page.waitForTimeout(wait)
  }

  for (const [seconds, name] of [
    [0.4, '1-seed'],
    [1.2, '2-growing'],
    [2.5, '3-growing'],
    [6, '4-grown'],
  ]) {
    await at(seconds)
    await shoot(name)
  }

  // Scratch diagonally across the middle of the logo.
  const box = await panel.locator('canvas').boundingBox()
  const from = { x: box.x + box.width * 0.3, y: box.y + box.height * 0.25 }
  const to = { x: box.x + box.width * 0.65, y: box.y + box.height * 0.75 }
  await page.mouse.move(from.x, from.y)
  await page.mouse.down()
  await page.mouse.move(to.x, to.y, { steps: 12 })
  await page.mouse.up()
  await shoot('5-scratched')
  await page.waitForTimeout(1000)
  await shoot('6-healing')
  await page.waitForTimeout(3000)
  await shoot('7-healed')

  // Every shot side by side, rendered by the browser itself.
  const strip = await browser.newPage({
    viewport: { width: 200 * shots.length, height: 230 },
  })
  const { readFileSync } = await import('node:fs')
  const images = shots
    .map(
      ({ name, path }) =>
        `<figure><img src="data:image/png;base64,${readFileSync(path).toString('base64')}"><figcaption>${name.slice(2)}</figcaption></figure>`
    )
    .join('')
  await strip.setContent(
    `<style>body{margin:0;display:flex;font:13px system-ui;background:#fff}
      figure{margin:0;width:200px;text-align:center;color:#6b7280}
      img{width:200px;height:200px;object-fit:cover;display:block}</style>${images}`
  )
  await strip.screenshot({ path: join(out, 'strip.png') })
  console.log(`strip: ${join(out, 'strip.png')}`)
} finally {
  await browser.close()
  await server.close()
}
