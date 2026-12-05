import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'

import { LivingLogo, type Look } from '../living-logo'

const model = new URLSearchParams(location.search).get('model') ?? 'oc'
const src = `/models/${model}.json`
const fallbackSrc = `/models/${model}.png`

type Meta = { iterations?: number; loss?: number; source?: string }

function Demo() {
  const [meta, setMeta] = useState<Meta | null | 'missing'>(null)
  const [look, setLook] = useState<Look>('cells')
  const [speed, setSpeed] = useState(60)
  const [interactive, setInteractive] = useState(true)
  const [generation, setGeneration] = useState(0)

  useEffect(() => {
    fetch(src)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.statusText))))
      .then((doc: { meta?: Meta }) => setMeta(doc.meta ?? {}))
      .catch(() => setMeta('missing'))
  }, [])

  if (meta === 'missing') {
    return (
      <main>
        <h1>Living logo</h1>
        <p className="notice">
          No trained model at <code>{src}</code> yet. From the repository root,
          run{' '}
          <code>
            python -m nca.train --text OC --out runs/oc --export
            web/public/models/oc.json
          </code>
          , then reload.
        </p>
      </main>
    )
  }

  const shared = {
    src,
    fallbackSrc,
    label: `${meta?.source ?? model} logo`,
    size: 280,
    look,
    stepsPerSecond: speed,
    interactive,
  }

  return (
    <main>
      <h1>Living logo</h1>
      <p>
        A neural cellular automaton: every cell runs the same tiny network, and
        together they grow the logo from a single cell. Drag across it to
        scratch it and watch it heal. Double-click to grow it again from one
        cell.
      </p>
      {meta && (
        <p className="meta">
          Model <code>{model}</code>
          {meta.iterations !== undefined && ` · ${meta.iterations} iterations`}
          {meta.loss !== undefined && ` · final loss ${meta.loss.toFixed(5)}`}
        </p>
      )}

      <div className="stage">
        <figure className="panel light">
          <LivingLogo key={`l${generation}`} {...shared} color="currentColor" />
          <figcaption>Light theme, tinted with currentColor</figcaption>
        </figure>
        <figure className="panel dark">
          <LivingLogo key={`d${generation}`} {...shared} color="currentColor" />
          <figcaption>Dark theme, same model</figcaption>
        </figure>
      </div>

      <div className="controls">
        <button type="button" onClick={() => setGeneration((g) => g + 1)}>
          Regrow both
        </button>
        <label>
          Look
          <select
            value={look}
            onChange={(e) => setLook(e.target.value as Look)}
          >
            <option value="cells">cells</option>
            <option value="smooth">smooth</option>
          </select>
        </label>
        <label>
          Speed
          <input
            type="range"
            min={10}
            max={240}
            step={10}
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
          />
          {speed} steps/s
        </label>
        <label>
          <input
            type="checkbox"
            checked={interactive}
            onChange={(e) => setInteractive(e.target.checked)}
          />
          Scratchable
        </label>
      </div>
    </main>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Demo />
  </StrictMode>
)
