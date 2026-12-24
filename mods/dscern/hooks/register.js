// dscern, an ML workbench: a pane with the project's context, its data and its plots, and a Python
// session that the person and Claude share. See ../README.md.

import { pane, PAGE } from './views.js'

const PANE = 'dscern'
const PLOTS_KEPT = 20

const state = {
  tab: 'context',
  project: null,
  projectError: null,
  variables: [],
  table: null,
  plots: [],
  plotIndex: 0,
  output: '',
  error: null,
  isBusy: false,
}

// The Python session: one process, one request at a time
let child = null
let unread = '' // what it has written after its last whole line
let complaints = '' // the end of its stderr, to explain a crash
let lastId = 0
let isOpen = false
let pythonOption = ''

const messageOf = (error) => String(error?.message ?? error)

// The .venv nearest to the project, which may be a folder inside a larger repository.
async function findPython($, root) {
  if (pythonOption) return pythonOption
  for (let folder = root; folder; folder = folder.slice(0, folder.lastIndexOf('/'))) {
    const own = folder + '/.venv/bin/python'
    if (await $.fs.exists(own)) return own
  }
  return 'python3'
}

async function startPython($) {
  const root = await $.session.root()
  const python = await findPython($, root)
  const opened = await $.process.open({ argv: [python, $.plugin.root + '/python/session.py'], cwd: root })
  child = opened.token
  unread = ''
  complaints = ''
}

// Reads until the reply to request `id`, skipping any left from a request that was cut short.
async function readReply($, token, id) {
  for (;;) {
    const end = unread.indexOf('\n')
    if (end >= 0) {
      const reply = JSON.parse(unread.slice(0, end))
      unread = unread.slice(end + 1)
      if (reply.id === id) return reply
      continue
    }
    const piece = await $.process.read({ token })
    if (piece.exit) throw new Error('Python stopped. ' + complaints.trim())
    if (piece.stream === 'stdout') unread += piece.text
    else complaints = (complaints + piece.text).slice(-2000)
  }
}

// Sends one request and returns its reply; a failure comes back as { error }.
async function request($, body) {
  if (state.isBusy) return { error: 'Python is still running something. Wait for it, or press Stop in dscern.', isRefused: true }
  state.isBusy = true
  $.ui.invalidate('ui.render')
  let token = null
  try {
    if (child === null) await startPython($)
    token = child
    lastId += 1
    await $.process.send({ token, text: JSON.stringify({ id: lastId, ...body }) + '\n' })
    return await readReply($, token, lastId)
  } catch (error) {
    // Python is gone unless a restart has already replaced it
    if (child === token) {
      child = null
      state.variables = []
      state.table = null
    }
    return { error: messageOf(error) }
  } finally {
    state.isBusy = false
    $.ui.invalidate('ui.render')
  }
}

async function runCode($, code) {
  const reply = await request($, { op: 'run', code })
  if (reply.isRefused) return reply
  state.output = reply.output ?? ''
  state.error = reply.error ?? null
  if (reply.variables) state.variables = reply.variables
  if (reply.plots?.length) {
    state.plots = [...state.plots, ...reply.plots].slice(-PLOTS_KEPT)
    state.plotIndex = state.plots.length - 1
  }
  // The table on screen may have changed or gone
  if (state.table && reply.variables) await viewTable($, state.table.name, state.table.offset)
  $.ui.invalidate('ui.render')
  return reply
}

async function viewTable($, name, offset) {
  const reply = await request($, { op: 'table', name, offset, limit: PAGE })
  if (reply.isRefused) return $.ui.toast(reply.error)
  state.table = reply.head ? reply : null
  $.ui.invalidate('ui.render')
}

// Runs what the person typed or pressed, and shows its plot if it drew one.
async function runForPerson($, code) {
  if (!code.trim()) return
  const reply = await runCode($, code)
  if (reply.isRefused) $.ui.toast(reply.error)
  else if (reply.plots?.length) state.tab = 'plots'
  $.ui.invalidate('ui.render')
  return reply
}

async function loadFile($, file) {
  const path = JSON.stringify(file.path)
  const reader = /\.(parquet|pq)$/i.test(file.path) ? 'read_parquet' : 'read_csv'
  const reply = await runForPerson($, `import pandas as pd\n${file.name} = pd.${reader}(${path})`)
  if (reply && !reply.error) await viewTable($, file.name, 0)
}

async function plotColumn($, name, index) {
  await runForPerson(
    $,
    `import matplotlib.pyplot as plt
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype
_column = ${name}.iloc[:, ${index}]
_figure, _axes = plt.subplots(figsize=(7, 4))
if is_datetime64_any_dtype(_column) or (is_numeric_dtype(_column) and not is_bool_dtype(_column) and _column.nunique() > 20):
    _axes.hist(_column.dropna(), bins=40)
    _axes.set_ylabel("rows")
else:
    _counts = _column.astype(str).value_counts().head(20)[::-1]
    _axes.barh(_counts.index, _counts.to_numpy())
    _axes.set_xlabel("rows")
_title = _axes.set_title(f"{_column.name} in ${name}")`,
  )
}

async function stopRun($) {
  if (child !== null && state.isBusy) await $.process.signal({ token: child, signal: 'SIGINT' })
}

async function restartPython($) {
  const old = child
  child = null
  state.variables = []
  state.table = null
  state.output = 'Python will start again with the next thing you run.'
  state.error = null
  if (old !== null) await $.process.close({ token: old })
  $.ui.invalidate('ui.render')
}

async function readProject($) {
  try {
    const root = await $.session.root()
    const python = await findPython($, root)
    const ran = await $.process.run([python, $.plugin.root + '/python/project.py', root])
    if (ran.exitCode !== 0) throw new Error(ran.stderr.trim().split('\n').at(-1))
    state.project = JSON.parse(ran.stdout)
    state.projectError = null
  } catch (error) {
    state.project = null
    state.projectError = "The project can't be read: " + messageOf(error)
  }
  $.ui.invalidate('ui.render')
}

// Puts a request to Claude in the prompt box, after any draft, for the person to edit and send.
async function askClaude($, text) {
  const draft = (await $.prompt.read()).text
  const filled = await $.prompt.fill({ text: draft.trim() ? draft + '\n' + text : text })
  if (!filled.isFilled) $.ui.toast("The prompt box can't take text right now. Close any open dialog and try again.")
}

// What Claude reads after a run.
function replyForClaude(reply) {
  const parts = []
  if (reply.output) parts.push(reply.output.trimEnd())
  if (reply.error) parts.push(reply.error.trimEnd())
  if (reply.plots?.length) parts.push(`${reply.plots.length} plot(s) added to dscern's Plots tab: ${reply.plots.map((p) => p.title).join(', ')}. The person can see them; you can't.`)
  const tables = (reply.variables ?? []).filter((v) => v.isTable).map((v) => `${v.name} (${v.detail})`)
  if (tables.length) parts.push('Tables in the session: ' + tables.join(', '))
  return parts.join('\n\n') || 'Done, with no output.'
}

export function register(on, options) {
  pythonOption = options?.python ?? ''

  on('session.start', async ($, e, next) => {
    await $.tool.register({
      name: 'python',
      title: 'dscern Python',
      description:
        "Run Python in dscern's live session, which the person sees and also types into. Variables stay between calls, so load data once and reuse it. The last expression's value is printed. Data frames appear in dscern's Data tab and matplotlib figures in its Plots tab. Prefer this to a one-off script for exploring data, checking results and drawing plots for the person.",
      inputSchema: { type: 'object', properties: { code: { type: 'string', description: 'Python code to run' } }, required: ['code'] },
      isDeferred: false,
      runsCode: true,
    })
    await $.command.register({ name: 'dscern', description: 'Open the ML workbench: project context, data and plots', immediate: true })
    return next(e)
  })

  on('command.run', { command: 'dscern' }, async ($) => {
    const opened = await $.ui.open({ id: PANE, title: 'dscern', focus: true })
    isOpen = true
    await readProject($)
    return opened.isPlaced !== false ? {} : { text: "dscern can't open here: " + opened.reason }
  })

  // Claude may have run an audit or an experiment
  on('turn.complete', async ($, e, next) => {
    if (isOpen && e.agentId === undefined) await readProject($)
    return next(e)
  })

  // tool.run comes after the permission check, so Claude's code is approved like any other
  on('tool.run', { tool: 'mcp__dscern__python' }, async ($, e, next) => {
    const stop = () => stopRun($)
    next.signal.addEventListener('abort', stop)
    try {
      return { result: replyForClaude(await runCode($, e.code)) }
    } finally {
      next.signal.removeEventListener('abort', stop)
    }
  })

  on('ui.render', { component: 'Pane' }, async ($, e, next) => {
    if (e.requestId !== PANE) return next(e)
    const redraw = () => $.ui.invalidate('ui.render')
    const act = {
      show: (tab) => {
        state.tab = tab
        redraw()
      },
      plot: (index) => {
        state.plotIndex = index
        redraw()
      },
      refresh: () => readProject($),
      ask: (text) => askClaude($, text),
      load: (file) => loadFile($, file),
      view: (name, offset) => viewTable($, name, offset),
      plotColumn: (name, index) => plotColumn($, name, index),
      run: (code) => runForPerson($, code),
      stop: () => stopRun($),
      restart: () => restartPython($),
    }
    return pane($.ui.resolve(e), state, act, e.props.bodyColumns)
  })
}
