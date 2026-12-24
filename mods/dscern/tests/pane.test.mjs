// Runs the mod's real code and its real Python session against a stand-in for Claude Code.
//
//     node --test mods/dscern/tests/pane.test.mjs
//
// The stand-in only covers the calls the mod makes. `claude plugin validate mods/dscern` checks
// the code against Claude Code itself, and how the pane looks can only be judged in the app.
// PYTHON names an interpreter with pandas and matplotlib; by default, plumb's own .venv.

import assert from 'node:assert/strict'
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { after, beforeEach, test } from 'node:test'

const HERE = resolve(import.meta.dirname, '..')
const PYTHON = process.env.PYTHON ?? resolve(HERE, '../../.venv/bin/python')
const children = new Set()
after(() => children.forEach((c) => c.kill('SIGKILL')))

function project() {
  const root = mkdtempSync(join(tmpdir(), 'dscern-'))
  writeFileSync(join(root, 'plumb.toml'), '[data]\ntrain = "train.csv"\ntest = "gone.csv"\nlabel = "y"\n')
  const rows = Array.from({ length: 40 }, (_, i) => `${i},${i % 3 ? 'north' : ''},${i % 2}`)
  writeFileSync(join(root, 'train.csv'), ['x,region,y', ...rows].join('\n'))
  return root
}

function held(argv, cwd) {
  const process_ = spawn(argv[0], argv.slice(1), { cwd })
  children.add(process_)
  const pieces = []
  let waiting = null
  const push = (piece) => (waiting ? (waiting(piece), (waiting = null)) : pieces.push(piece))
  process_.stdout.setEncoding('utf8').on('data', (text) => push({ stream: 'stdout', text }))
  process_.stderr.setEncoding('utf8').on('data', (text) => push({ stream: 'stderr', text }))
  process_.on('close', (exitCode) => push({ exit: { exitCode } }))
  return { process_, read: () => (pieces.length ? Promise.resolve(pieces.shift()) : new Promise((r) => (waiting = r))) }
}

const element = (type) => (props) => ({ type, props, children: props.children ?? [] })

async function load(root, python = PYTHON) {
  const { register } = await import(`../hooks/register.js?${Math.random()}`)
  const hooks = []
  register((name, matcher, hook) => hooks.push({ name, hook: hook ?? matcher }), { python })
  const seen = { toasts: [], filled: [], opened: [], tools: [] }
  const held_ = new Map()
  const $ = {
    plugin: { name: 'dscern', root: HERE },
    session: { root: async () => root },
    fs: { exists: async (path) => existsSync(path) },
    ui: {
      invalidate() {},
      toast: (text) => seen.toasts.push(text),
      open: async (pane) => (seen.opened.push(pane), { isPlaced: true }),
      resolve: () => Object.fromEntries(['Box', 'Text', 'Button', 'Input', 'Select', 'Code', 'Image'].map((t) => [t, element(t)])),
    },
    prompt: {
      read: async () => ({ text: 'my draft', cursor: 0 }),
      fill: async ({ text }) => (seen.filled.push(text), { isFilled: true }),
    },
    command: { register: async () => {} },
    tool: { register: async (tool) => seen.tools.push(tool) },
    process: {
      run: async (argv) => {
        const ran = spawnSync(argv[0], argv.slice(1), { cwd: root, encoding: 'utf8' })
        return { exitCode: ran.status, stdout: ran.stdout, stderr: ran.stderr }
      },
      open: async ({ argv, cwd }) => {
        const token = Symbol('child')
        held_.set(token, held(argv, cwd))
        return { token }
      },
      send: async ({ token, text }) => void held_.get(token).process_.stdin.write(text),
      read: ({ token }) => held_.get(token).read(),
      signal: async ({ token, signal }) => void held_.get(token).process_.kill(signal),
      close: async ({ token }) => void held_.get(token).process_.kill('SIGKILL'),
    },
  }
  const fire = (name, e = {}, signal = new AbortController().signal) =>
    hooks.find((h) => h.name === name).hook($, e, Object.assign(async () => 'next', { signal }))
  const draw = () => fire('ui.render', { requestId: 'dscern', props: { bodyColumns: 80 } })
  const all = async () => {
    const flat = (node) => (typeof node === 'string' ? [] : [node, ...node.children.flatMap(flat)])
    return flat(await draw())
  }
  const control = async (key) => {
    const found = (await all()).filter((n) => n.props.key === key)
    assert.equal(found.length, 1, `one control named ${key}`)
    return found[0].props
  }
  const text = async () => (await all()).flatMap((n) => [...n.children.filter((c) => typeof c === 'string'), n.props.label, n.props.source?.png ? '' : n.props.source]).filter(Boolean).join('\n')
  return {
    seen, fire, draw, all, text,
    press: async (key) => (await control(key)).onPress(),
    type: async (value) => (await control('code')).onSubmit(value),
    pick: async (key, value) => (await control(key)).onSelect(value),
    python: async (code, signal) => (await fire('tool.run', { code }, signal)).result,
  }
}

let mod
beforeEach(async () => {
  mod = await load(project())
  await mod.fire('session.start')
  await mod.fire('command.run')
})

test('/dscern opens on the project, and a button only fills the prompt box', async () => {
  assert.equal(mod.seen.opened[0].id, 'dscern')
  assert.match(await mod.text(), /No audit yet/)
  await mod.press('audit')
  assert.match(mod.seen.filled[0], /^my draft\nRun `plumb audit`/)
})

test('loading a file shows it as a table that can be paged', async () => {
  await mod.press('tab-data')
  assert.match(await mod.text(), /gone\.csv is missing/)
  await mod.press('load-train')
  assert.match(await mod.text(), /Rows 1 to 15 of 40/)
  assert.match(await mod.text(), /14 missing/)
  await mod.press('next-rows')
  await mod.press('next-rows')
  assert.match(await mod.text(), /Rows 31 to 40 of 40/)
  await assert.rejects(mod.press('next-rows'), /one control named/)
  await mod.press('previous-rows')
  assert.match(await mod.text(), /Rows 16 to 30 of 40/)
})

test('plotting a column shows the plot', async () => {
  await mod.press('tab-data')
  await mod.press('load-train')
  await mod.pick('plot-column', '0')
  await mod.press('tab-data')
  await mod.pick('plot-column', '1')
  assert.match(await mod.text(), /2 of 2: region in train/)
  await mod.press('previous-plot')
  assert.match(await mod.text(), /1 of 2: x in train/)
  const image = (await mod.all()).find((n) => n.type === 'Image').props
  assert.ok(image.columns <= 80 && image.rows <= 50 && image.source.png.startsWith('iVBOR'))
})

test('Claude and the person share one session', async () => {
  assert.equal(mod.seen.tools[0].name, 'python')
  assert.match(await mod.python('import pandas as pd\ndf = pd.DataFrame({"a": [1, 2]})\nlen(df)'), /^2\n\nTables in the session: df \(2 rows × 1 columns\)$/)
  await mod.press('tab-data')
  await mod.type('df.a.sum() + 40')
  assert.match(await mod.text(), /43/)
  await mod.press('view-df')
  await mod.python('del df')
  assert.doesNotMatch(await mod.text(), /Rows 1 to/)
})

test('an error, a crash and a restart are all recoverable', async () => {
  await mod.press('tab-data')
  assert.match(await mod.python('1 / 0'), /ZeroDivisionError/)
  assert.match(await mod.python('import os; os._exit(3)'), /Python stopped/)
  assert.equal(await mod.python('1 + 1'), '2')
  await mod.python('kept = 1')
  await mod.press('restart')
  assert.match(await mod.python('kept'), /NameError/)
})

test('a running session refuses a second run, and Stop or an interrupt ends the first', async () => {
  await mod.press('tab-data')
  for (const stop of ['button', 'interrupt']) {
    const interrupt = new AbortController()
    await mod.python('x = 5')
    const running = mod.python('import time\ntime.sleep(60)', interrupt.signal)
    await new Promise((r) => setTimeout(r, 300))
    assert.match(await mod.text(), /Running…/)
    assert.match(await mod.python('x'), /still running/)
    stop === 'button' ? await mod.press('stop') : interrupt.abort()
    assert.match(await running, /Stopped/)
    assert.equal(await mod.python('x'), '5')
  }
})

test('every control and element the app needs a key for has its own', async () => {
  for (const tab of ['context', 'data', 'plots']) {
    await mod.press('tab-' + tab)
    const keys = (await mod.all()).filter((n) => ['Button', 'Input', 'Select'].includes(n.type)).map((n) => n.props.key)
    assert.ok(keys.every(Boolean))
    assert.equal(new Set(keys).size, keys.length)
  }
})

test('with no Python named, the nearest .venv above the project is used', async () => {
  const root = project()
  const inner = join(root, 'examples', 'churn')
  mkdirSync(inner, { recursive: true })
  mkdirSync(join(root, '.venv', 'bin'), { recursive: true })
  const python = join(root, '.venv', 'bin', 'python')
  writeFileSync(python, `#!/bin/sh\nFOUND_VENV=yes exec "${PYTHON}" "$@"\n`, { mode: 0o755 })
  const nested = await load(inner, '')
  assert.equal(await nested.python('import os; os.environ.get("FOUND_VENV")'), "'yes'")
  assert.equal(await nested.python('os.path.basename(os.getcwd())'), "'churn'")
})
