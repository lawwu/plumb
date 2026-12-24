// What the pane draws. Nothing here calls the mods API: `el` holds the elements of the app
// that is drawing, `state` what to show, and `act` what the controls do.

const TABS = [
  ['context', 'Context', '1'],
  ['data', 'Data', '2'],
  ['plots', 'Plots', '3'],
]
const EXPERIMENTS_SHOWN = 8
const MINOR = 'Worth improving' // a group in python/project.py
const OUTPUT_SHOWN = 3000

export const PAGE = 15

const line = (el, text, props = {}) => el.Text({ ...props, children: [text || ' '] })
const heading = (el, text) => line(el, text, { weight: 'semibold' })
const dim = (el, text) => line(el, text, { dimColor: true })
const column = (el, children, props = {}) => el.Box({ flexDirection: 'column', ...props, children })
const row = (el, children) =>
  el.Box({ flexDirection: 'row', flexWrap: 'wrap', columnGap: 2, children })

export function pane(el, state, act, width) {
  const body = { context, data, plots }[state.tab](el, state, act, width)
  return column(el, [tabs(el, state, act), ...body], { rowGap: 1 })
}

function tabs(el, state, act) {
  return row(
    el,
    TABS.map(([name, label, hotkey]) =>
      el.Button({
        key: 'tab-' + name,
        label: name === 'plots' && state.plots.length ? `${label} (${state.plots.length})` : label,
        hotkey,
        plain: true,
        dimColor: state.tab !== name,
        onPress: () => act.show(name),
      }),
    ),
  )
}

// Context

function context(el, state, act) {
  const refresh = el.Button({ key: 'refresh', label: 'Refresh', onPress: act.refresh })
  const project = state.project
  if (!project) {
    return [state.projectError ? line(el, state.projectError, { color: 'error' }) : dim(el, 'Reading the project…'), refresh]
  }
  const record = project.record
  return [
    summary(el, project),
    ...(project.hasConfig ? [] : [setUp(el, act)]),
    ...(record
      ? [
          ...checkAgain(el, record, act),
          ...audit(el, record, act),
          decisions(el, record, act),
          experiments(el, record, act),
        ]
      : []),
    refresh,
  ]
}

function summary(el, project) {
  const last = project.record?.audit
  const score = last && (last.value === null ? '' : `${last.metric} ${last.value.toFixed(3)} on test, `) + `ML Test Score ${last.score}`
  const changed = project.record?.changed ?? []
  return column(el, [
    heading(el, project.name),
    ...(project.problem ? [line(el, project.problem, { color: 'warning' })] : []),
    ...(last?.label ? [line(el, 'Predicts ' + last.label)] : []),
    ...(last ? [line(el, score), dim(el, 'Audited ' + last.on)] : []),
    ...(changed.length ? [line(el, `The ${changed.join(' and ')} changed since that audit.`, { color: 'warning' })] : []),
  ])
}

function setUp(el, act) {
  return column(el, [
    line(el, "There is no plumb.toml here, so dscern can't tell which files hold the data and model."),
    el.Button({
      key: 'set-up',
      label: 'Ask Claude to set it up',
      onPress: () => act.ask("Set up plumb.toml for this project: find the training and test data, the label, the date column and the model. Ask me about anything you can't tell from the files."),
    }),
  ])
}

function checkAgain(el, record, act) {
  const items = [
    ...record.decisions
      .filter((d) => d.state === 'recheck')
      .map((d) => ({ text: d.decision, why: d.reason, prompt: `Check whether this decision still holds: "${d.decision}" (we chose it because: ${d.why}). ${d.reason} Look at the evidence, then tell me what you found. If it holds, confirm it with \`plumb decide --confirm ${d.id}\`; if not, suggest what should replace it.` })),
    ...record.checkAgain.map((q) => ({ text: q.ask, why: q.why, prompt: `Help me check this answer in ml-review.toml again. Question: ${q.ask} ${q.why}` })),
  ]
  if (!items.length) return []
  return [
    column(el, [
      heading(el, 'Check again'),
      ...items.flatMap((item, i) => [
        line(el, '• ' + item.text, { color: 'warning' }),
        dim(el, '  ' + item.why),
        el.Button({ key: 'again-' + i, label: 'Ask Claude to check', plain: true, onPress: () => act.ask(item.prompt) }),
      ]),
    ]),
  ]
}

function audit(el, record, act) {
  if (!record.audit) {
    return [
      column(el, [
        heading(el, 'Audit'),
        dim(el, 'No audit yet.'),
        el.Button({ key: 'audit', label: 'Ask Claude to run one', onPress: () => act.ask('Run `plumb audit` on this project and tell me what to fix first.') }),
      ]),
    ]
  }
  const groups = [...new Set(record.audit.toDo.map((a) => a.group))]
  return groups.map((group) =>
    group === MINOR ? minor(el, record, act) : column(el, [
      heading(el, group),
      ...record.audit.toDo.flatMap((item, i) =>
        item.group !== group
          ? []
          : [
              line(el, '• ' + item.title),
              ...(item.found ? [dim(el, '  ' + item.found)] : []),
              el.Button({ key: 'fix-' + i, label: 'Ask Claude to fix it', plain: true, onPress: () => act.ask(`plumb's audit says: ${item.title}. ${item.found ? item.found + '. ' : ''}Check that this is a real problem here, then fix it.`) }),
            ],
      ),
    ]),
  )
}

// The least urgent problems, as titles only, so that they don't bury the rest.
function minor(el, record, act) {
  return column(el, [
    heading(el, MINOR),
    ...record.audit.toDo.filter((a) => a.group === MINOR).map((a) => dim(el, '• ' + a.title)),
    el.Button({ key: 'minor', label: 'Ask Claude which to do', plain: true, onPress: () => act.ask(`Look at what plumb's audit lists as "${MINOR}" and tell me which are worth doing in this project, and why.`) }),
  ])
}

function decisions(el, record, act) {
  const standing = record.decisions.filter((d) => d.state !== 'recheck')
  return column(el, [
    heading(el, 'Decisions'),
    ...(standing.length ? [] : [dim(el, record.decisions.length ? 'All of them need checking again.' : 'None recorded yet.')]),
    ...standing.flatMap((d) => [line(el, '• ' + d.decision), dim(el, '  ' + d.why + (d.state === 'unaudited' ? ' (the next audit will check this)' : ''))]),
    el.Button({ key: 'decide', label: 'Ask Claude to record one', onPress: () => act.ask('Record this decision with `plumb decide`, with its reason and the plumb check it rests on, if there is one: ') }),
  ])
}

function experiments(el, record, act) {
  const run = record.experiments[0]
  const tries = run ? run.tries.filter((t) => t.n !== '0').reverse() : []
  const left = tries.length - EXPERIMENTS_SHOWN
  return column(el, [
    heading(el, 'Experiments'),
    ...(run ? [dim(el, `${run.tag}, by ${run.metric}. ${run.verdict ?? 'Not finished.'}`)] : [dim(el, 'None saved yet.')]),
    ...(run?.data_changed ? [line(el, 'The data changed since, so these results may not hold.', { color: 'warning' })] : []),
    ...tries.slice(0, EXPERIMENTS_SHOWN).map((t) => line(el, `${t.n}. ${t.description}: ${t.status}${t.gain ? ', ' + t.gain : ''}`)),
    ...(left > 0 ? [dim(el, `and ${left} earlier`)] : []),
    el.Button({
      key: 'next-step',
      label: 'Ask Claude what to try next',
      onPress: () => act.ask('Run `plumb context` and look at the data, then suggest the one experiment to try next, why, and what result you expect. Wait for my go-ahead before you run it.'),
    }),
  ])
}

// Data

function data(el, state, act) {
  const files = state.project?.files ?? []
  const tables = state.variables.filter((v) => v.isTable)
  const others = state.variables.filter((v) => !v.isTable)
  return [
    ...(files.length
      ? [
          row(
            el,
            files.map((file) =>
              file.exists
                ? el.Button({ key: 'load-' + file.name, label: 'Load ' + file.name, onPress: () => act.load(file) })
                : dim(el, `${file.path} is missing`),
            ),
          ),
        ]
      : []),
    column(el, [
      heading(el, 'Variables'),
      ...(state.variables.length ? [] : [dim(el, 'None yet. Load a file, or run some Python below.')]),
      ...tables.map((v) =>
        row(el, [
          el.Button({ key: 'view-' + v.name, label: v.name, onPress: () => act.view(v.name, 0) }),
          dim(el, v.detail),
        ]),
      ),
      ...others.map((v) => line(el, `${v.name}  ${v.type}${v.detail ? '  ' + v.detail : ''}`, { wrap: 'truncate-end' })),
    ]),
    ...(state.table ? [table(el, state.table, act)] : []),
    console_(el, state, act),
  ]
}

function table(el, t, act) {
  const first = t.body.length ? t.offset + 1 : 0
  const last = t.offset + t.body.length
  const lines = tableLines(t)
  const hidden = t.columns - t.head.length
  return column(el, [
    heading(el, t.name),
    dim(el, `Rows ${first.toLocaleString('en-US')} to ${last.toLocaleString('en-US')} of ${t.rows.toLocaleString('en-US')}` + (hidden > 0 ? `, first ${t.head.length} of ${t.columns} columns` : '')),
    column(
      el,
      lines.map((text, i) => line(el, text, { mono: true, wrap: 'truncate-end', ...(i === 0 ? { weight: 'semibold' } : i < lines.length - t.body.length ? { dimColor: true } : {}) })),
      { overflowX: 'scroll' },
    ),
    row(el, [
      ...(t.offset > 0 ? [el.Button({ key: 'previous-rows', label: 'Previous rows', onPress: () => act.view(t.name, Math.max(0, t.offset - PAGE)) })] : []),
      ...(last < t.rows ? [el.Button({ key: 'next-rows', label: 'Next rows', onPress: () => act.view(t.name, last) })] : []),
    ]),
    ...(t.head.length
      ? [
          el.Select({
            key: 'plot-column',
            label: 'Plot a column',
            options: [{ value: '', label: 'Choose…' }, ...t.head.map((c, i) => ({ value: String(i), label: c.name || `Column ${i + 1}` }))],
            value: '',
            onSelect: (value) => value && act.plotColumn(t.name, Number(value)),
          }),
        ]
      : []),
  ])
}

// The table as lines of equal width: names, types, missing values if there are any, then rows.
function tableLines(t) {
  const hasMissing = t.head.some((c) => c.missing)
  const columns = t.head.map((c, i) => {
    const cells = [c.name, c.type, ...(hasMissing ? [c.missing ? `${c.missing} missing` : ''] : []), ...t.body.map((r) => r[i])]
    const width = Math.max(...cells.map((cell) => [...cell].length))
    return cells.map((cell) => cell + ' '.repeat(width - [...cell].length))
  })
  return Array.from({ length: t.body.length + (hasMissing ? 3 : 2) }, (_, i) => columns.map((c) => c[i]).join('  '))
}

// Plots

function plots(el, state, act, width) {
  const plot = state.plots[state.plotIndex]
  if (!plot) return [dim(el, 'No plots yet. Choose a column in the Data tab, or draw one with matplotlib.'), console_(el, state, act)]
  return [
    row(el, [
      ...(state.plotIndex > 0 ? [el.Button({ key: 'previous-plot', label: 'Previous', onPress: () => act.plot(state.plotIndex - 1) })] : []),
      line(el, `${state.plotIndex + 1} of ${state.plots.length}: ${plot.title}`),
      ...(state.plotIndex < state.plots.length - 1 ? [el.Button({ key: 'next-plot', label: 'Next', onPress: () => act.plot(state.plotIndex + 1) })] : []),
    ]),
    el.Image
      ? el.Image({ key: 'plot', source: { png: plot.png }, alt: `${plot.title} (this app can't show the picture)`, ...cellsFor(plot, width) })
      : dim(el, "This app can't show pictures."),
    console_(el, state, act),
  ]
}

// The size of a picture in character cells, which are about twice as tall as they are wide.
function cellsFor({ width, height }, available) {
  const ratio = height / width / 2
  const columns = Math.max(1, Math.min(100, Math.floor(available), Math.floor(50 / ratio)))
  return { columns, rows: Math.max(1, Math.round(columns * ratio)) }
}

// Console, under both the Data and the Plots tab

function console_(el, state, act) {
  const text = state.output.length > OUTPUT_SHOWN ? '…' + state.output.slice(-OUTPUT_SHOWN) : state.output
  return column(el, [
    heading(el, 'Python'),
    el.Input({ key: 'code', placeholder: 'Python to run, such as train.describe()', value: '', rows: 3, submitLabel: 'run', onSubmit: act.run }),
    row(el, [
      ...(state.isBusy ? [dim(el, 'Running…'), el.Button({ key: 'stop', label: 'Stop', onPress: act.stop })] : []),
      el.Button({ key: 'restart', label: 'Restart Python', dimColor: true, onPress: act.restart }),
    ]),
    ...(text ? [el.Code({ source: text, language: 'text', wrap: 'wrap' })] : []),
    ...(state.error ? [line(el, state.error, { color: 'error', mono: true })] : []),
  ])
}
