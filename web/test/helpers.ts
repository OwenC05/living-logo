import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'

import { parseWeights, type NcaWeights } from '../src/living-logo/weights'
import { parseFixture, type ParityFixture } from '../src/reference/fixtures'

export const PUBLIC = join(import.meta.dirname, '..', 'public')

export function readJson(path: string): unknown {
  return JSON.parse(readFileSync(path, 'utf8'))
}

/** Weights by URL path, as the browser would fetch them ('/models/oc.json'). */
export function weightsAt(url: string): NcaWeights {
  return parseWeights(readJson(join(PUBLIC, ...url.split('/').filter(Boolean))))
}

export function fixtures(): { name: string; fixture: ParityFixture }[] {
  const dir = join(PUBLIC, 'fixtures')
  if (!existsSync(dir)) return []
  return readdirSync(dir)
    .filter((name) => name.startsWith('parity-') && name.endsWith('.json'))
    .sort()
    .map((name) => ({ name, fixture: parseFixture(readJson(join(dir, name))) }))
}
