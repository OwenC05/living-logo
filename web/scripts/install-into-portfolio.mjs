// Copy the living logo into a Next.js app such as the Portfolio.
//
//   npm run portfolio -- --to ../../Portfolio
//   npm run portfolio -- --to ../../Portfolio --model oc --dry-run
//
// Writes only these paths inside the app, replacing earlier copies:
//   components/living-logo/   the component and its WebGL runtime
//   public/nca/<model>.json   the weights
//   public/nca/<model>.png    the still image
// Change the code here, in web/src/living-logo, and copy again.

import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from 'node:fs'
import { join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'

const { values } = parseArgs({
  options: {
    to: { type: 'string' },
    model: { type: 'string', default: 'oc' },
    components: { type: 'string', default: 'components/living-logo' },
    public: { type: 'string', default: 'public/nca' },
    'dry-run': { type: 'boolean', default: false },
  },
})

const fail = (message) => {
  console.error(`error: ${message}`)
  process.exit(1)
}

if (!values.to) fail('pass --to <path to the Next.js app>')
const web = fileURLToPath(new URL('..', import.meta.url))
const app = resolve(values.to)
const dryRun = values['dry-run']

const pkgPath = join(app, 'package.json')
if (!existsSync(pkgPath)) fail(`${app} has no package.json`)
const pkg = JSON.parse(readFileSync(pkgPath, 'utf8'))
if (!pkg.dependencies?.next && !pkg.devDependencies?.next) {
  fail(`${app} does not depend on next`)
}

const SOURCES = [
  'LivingLogo.tsx',
  'runtime.ts',
  'shaders.ts',
  'hash.ts',
  'weights.ts',
  'index.ts',
]
const copies = SOURCES.map((name) => [
  join(web, 'src', 'living-logo', name),
  join(app, values.components, name),
])
for (const ext of ['json', 'png']) {
  copies.push([
    join(web, 'public', 'models', `${values.model}.${ext}`),
    join(app, values.public, `${values.model}.${ext}`),
  ])
}
for (const [from] of copies) {
  if (!existsSync(from)) {
    fail(`${relative(web, from)} is missing; train and export the model first`)
  }
}

const note = join(app, values.components, 'README.md')
const noteText = `# living-logo (copied)

These files are copied from the living-logo repository
(\`web/src/living-logo\`) by \`npm run portfolio\`. Change them there and copy
again; edits made here are overwritten. The weights and still image live in
\`${values.public}/\`.
`

for (const [from, to] of copies) {
  console.log(
    `${dryRun ? 'would copy' : 'copy'} ${relative(web, from)} -> ${relative(app, to)}`
  )
  if (!dryRun) {
    mkdirSync(join(to, '..'), { recursive: true })
    copyFileSync(from, to)
  }
}
console.log(`${dryRun ? 'would write' : 'write'} ${relative(app, note)}`)
if (!dryRun) writeFileSync(note, noteText)

const url = `/${values.public.replace(/^public\/?/, '')}/${values.model}`
console.log(`
Use it in a page or component:

  import { LivingLogo } from '@/${values.components}'

  <LivingLogo
    src="${url}.json"
    fallbackSrc="${url}.png"
    label="Logo"
    color="currentColor"
    className="text-blue-600 dark:text-blue-400"
    size={220}
  />
`)
