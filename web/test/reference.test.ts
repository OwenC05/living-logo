import { describe, expect, it } from 'vitest'

import { fixtureState } from '../src/reference/fixtures'
import { compareStates, rollout } from '../src/reference/cpu'
import { fixtures, weightsAt } from './helpers'

// The TypeScript step against PyTorch, from the same seed with the same
// update masks. Both work in float32, so only rounding should differ.
describe('CPU reference matches PyTorch', () => {
  for (const { name, fixture } of fixtures()) {
    it(name, () => {
      const w = weightsAt(fixture.weightsUrl)
      const steps = fixture.states.map((s) => s.step)
      const states = rollout(
        w,
        fixture.grid,
        fixture.seed,
        fixture.hashSeed,
        steps
      )
      for (const step of steps) {
        const want = fixtureState(fixture, step)
        const got = states.get(step)
        expect(got).toBeDefined()
        const diff = compareStates(got!, want, fixture.grid, w.aliveThreshold)
        expect(diff.aliveMismatch, `alive cells at step ${step}`).toBe(0)
        expect(diff.maxAbs, `max difference at step ${step}`).toBeLessThan(1e-4)
      }
    })
  }
})
