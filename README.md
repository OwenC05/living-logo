# Living logo

A logo that grows from a single cell and heals when you scratch it.

It is a neural cellular automaton (NCA). Every cell of a 72×72 grid runs the
same tiny neural network and sees only its eight neighbours, yet together the
cells grow the logo, hold its shape and rebuild it after damage. The network is
trained in PyTorch, runs in the browser on the GPU with WebGL2 and ships as a
React component for the Next.js portfolio.

The method follows Mordvintsev, Randazzo, Niklasson and Levin,
[Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/)
(Distill, 2020).

## How it works

**State.** Each cell holds 16 numbers: colour and alpha (RGBA) plus 12 hidden
channels that the cells learn to use as chemical-like signals.

**One step.** Each cell:

1. perceives its 3×3 neighbourhood through three fixed filters per channel
   (identity, Sobel x and Sobel y), which gives 48 numbers;
2. passes them through a two-layer network (48 → 128 → 16, ReLU), which gives
   8,320 parameters in total;
3. adds the result to its state, but only for a random half of the cells,
   so the cells never update in lockstep;
4. is cleared if no cell in its 3×3 block has alpha above 0.1, both before
   and after the update.

**Training** (`nca/train.py`) uses the regeneration setup from the paper:

- a pool of 1024 states;
- batches of 8, each rolled out for 64–96 steps;
- the worst sample in each batch restarts from the seed;
- the three best samples are damaged with a random circle (or, with
  `--damage-shape`, an eraser-like stroke), so the rule learns to repair
  itself.

Gradient checkpointing keeps backpropagation through 96 steps within about
640 MB of GPU memory, so a 4 GB laptop GPU is enough.

**In the browser** (`web/src/living-logo`):

- The state lives in four RGBA32F textures, written together with multiple
  render targets.
- Each step is two passes: an update, then the alive mask, which also applies
  the eraser.
- Three buffers rotate, so the mask pass can see the state both before and
  after the update.
- The weights sit in one small float texture.

**Testing it.** The cells that update at each step are chosen by a stateless
integer hash (lowbias32) rather than a random generator. That makes PyTorch, a
plain TypeScript reference and the WebGL shaders compute the exact same
rollout, so they can be compared to rounding error instead of statistically.

## Layout

```text
nca/                  PyTorch: model, training, evaluation, export, parity fixtures
tests/                pytest
targets/              training targets saved as images (oc.png)
docs/snapshots/       pictures of the demo taken by npm run snapshot
web/
  src/living-logo/    WebGL2 runtime and React component (copied into the portfolio)
  src/reference/      TypeScript reference step, used by the tests
  src/demo/           demo page (index.html)
  src/parity/         GPU parity page (parity.html)
  test/               Vitest
  scripts/            parity.mjs, snapshot.mjs, install-into-portfolio.mjs
  public/models/      exported models: weights (.json) and still image (.png)
  public/fixtures/    parity fixtures written by nca.reference
```

## Setup

Python 3.10 or later, from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
```

Use the CUDA build that matches your driver (see
[pytorch.org](https://pytorch.org/get-started/locally/)). Training also runs
on the CPU, only much more slowly.

Node 20 or later, for the web side:

```powershell
cd web
npm install
```

## Train a logo

```powershell
.venv\Scripts\python -m nca.train --text OC --out runs/oc --export web/public/models/oc.json
```

- `--image logo.png` grows a picture instead of text. Use a PNG with a
  transparent background; it is fitted into a 40×40-cell square.
- Text is drawn in the first font installed out of Segoe UI Black, Arial
  Bold and DejaVu Sans Bold, so Linux draws different letters from Windows.
  To train the same OC anywhere, use `--image targets/oc.png` in place of
  `--text OC`. That file is the exact Segoe UI Black target, saved on Windows
  with `python -m nca.target --text OC --out targets/oc.png`.
- Other options: `--color` (default `#2563eb`), `--font` (path to a .ttf),
  `--size` (cells, default 40), `--iters` (default 8000) and `--damage-shape`
  (`circle`, the default, `stroke` or `mixed`). See
  `python -m nca.train --help` for the full list.
- Every 500 iterations the run writes a checkpoint and a preview,
  `runs/oc/rollout-*.png`. Each preview shows growth from the seed, a cut at
  step 1000 and the regrowth. `metrics.json` is written at the end.
- Ctrl+C saves the checkpoint. Export it any time with
  `python -m nca.export --checkpoint runs/oc/checkpoint.pt --out web/public/models/oc.json`.

The export writes the weights (about 45 KB of JSON) and a PNG of the grown logo
next to them. The component shows that PNG when it cannot animate.

## Check it

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m nca.evaluate runs/oc/checkpoint.pt --sheet runs/oc/scratches.png
.venv\Scripts\python -m nca.reference --weights web/public/models/oc.json --out web/public/fixtures/parity-oc-32.json
cd web
npm test            # TypeScript reference against PyTorch
npm run parity      # WebGL2 in headless Edge against PyTorch
npm run typecheck
```

`nca.evaluate` checks a trained model in about a minute on a GPU. It leaves
the logo running for 36,000 steps, which is 10 minutes in the browser. It also
scratches the logo diagonally and horizontally the way the eraser does, four
trials of each, and counts the trials that run away within 4,800 steps.

`npm run parity` uses the Edge already installed on Windows (`--chrome` for
Chrome) and tries the GPU first, then software WebGL.

`npm run snapshot` opens the demo in the same headless browser and saves
pictures of the logo growing, being scratched with the mouse and healing, plus
a strip of all of them, to `docs/snapshots/`.

## Results

The OC model in `web/public/models/` was trained for 8000 iterations, which
took 127 minutes on a laptop RTX 3050 Ti. Here it is in headless Edge
(`npm run snapshot`), growing, scratched with the mouse and repairing:

![The OC logo growing from one cell, scratched diagonally and repairing, in headless Edge](docs/snapshots/strip.png)

- **Parity.** WebGL2 on an Intel UHD integrated GPU matches PyTorch to
  1.9e-6 after 32 steps, and no cell is alive on one side and dead on the
  other.
- **Speed.** A step takes 0.42 ms on that GPU, so 60 steps a second use about
  25 ms of GPU time per second.
- **float16.** After 500 steps, float16 and float32 agree on every alive cell
  (largest colour difference 0.019), so devices without float32 render
  targets show the same logo.
- **Stability.** Left alone for 36,000 steps (10 minutes at 60 steps a
  second), all four trials in `nca.evaluate` hold the logo, with the loss
  staying at 1e-5.
- **Known issue.** The model was trained on round holes only, and a scratch
  through both letters can set off runaway growth. The logo repairs, then a
  leftover fragment grows extra letters, which spread until they fill the
  grid. In `nca.evaluate`, 2 of 8 scratched trials ran away within 4,800
  steps (80 seconds). Training with `--damage-shape mixed` is the planned
  fix.

## Demo

```powershell
cd web
npm run dev
```

Open the URL Vite prints. The page shows the model on a light and a dark panel,
with controls for the look, the speed and scratching. `?model=name` loads
`web/public/models/name.json`.

## Use it in the portfolio

```powershell
cd web
npm run portfolio -- --to ..\..\Portfolio
```

This copies the component into `components/living-logo/` and the model into
`public/nca/`, and changes nothing else. Then:

```tsx
import { LivingLogo } from '@/components/living-logo'

;<LivingLogo
  src="/nca/oc.json"
  fallbackSrc="/nca/oc.png"
  label="OC logo"
  color="currentColor"
  className="text-blue-600 dark:text-blue-400"
  size={220}
/>
```

| Prop             | Default   | What it does                                                                                                                                                                 |
| ---------------- | --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src`            | required  | Weights exported by `nca.export`.                                                                                                                                            |
| `fallbackSrc`    | required  | Still image shown without WebGL2 or with reduced motion.                                                                                                                     |
| `label`          | required  | Accessible name.                                                                                                                                                             |
| `size`           | `240`     | Width and height, in pixels or any CSS length.                                                                                                                               |
| `color`          | none      | Paints the logo in a CSS colour instead of the trained colours. `currentColor` follows the text colour, so Tailwind classes such as `dark:text-blue-400` theme it. |
| `look`           | `'cells'` | `'cells'` draws crisp squares; `'smooth'` blends between cells.                                                                                                              |
| `stepsPerSecond` | `60`      | Simulation speed.                                                                                                                                                            |
| `interactive`    | `true`    | Drag to scratch (mouse or touch); double-click to regrow.                                                                                                                    |

Behaviour:

- **Growth.** The logo starts growing when it first scrolls into view, so
  visitors see it happen, and pauses while off screen.
- **Fallbacks.** Visitors who prefer reduced motion, and browsers without
  WebGL2 or float render targets, get the still image. With `color` set, the
  image is used as a mask, so it is tinted too.
- **Rendering.** It works in float32 where the GPU allows and in float16
  otherwise.
- **Cleanup.** Each mount creates its own canvas and context and releases them
  on unmount, so React Strict Mode and client-side navigation do not leak
  WebGL contexts.

## Credits

- Alexander Mordvintsev, Ettore Randazzo, Eyvind Niklasson and Michael Levin,
  "Growing Neural Cellular Automata", Distill, 2020.
  [doi:10.23915/distill.00023](https://doi.org/10.23915/distill.00023)
- The lowbias32 hash is by Chris Wellons.
