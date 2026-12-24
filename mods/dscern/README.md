# dscern

Say "discern". An RStudio-like pane for ML projects, inside Claude Code: what is known about the
project, the data in a live Python session, and its plots. You and Claude share the session, so what
either of you loads, the other can use. This is a prototype.

| Tab | What it shows |
| --- | --- |
| Context | plumb's record of the project: decisions to check again, problems from the last audit, decisions, experiments |
| Data | the session's variables, any data frame as a table, and a plot of any column |
| Plots | the last 20 matplotlib figures, whoever drew them |

Both the Data and Plots tabs have a box for running Python. Buttons that start with "Ask Claude" write
a request in the prompt box and leave you to edit and send it.

## Try it

You need Claude Code 2.1.337 or later: `/status` in a local session of the desktop app's Code tab
shows its version. Your project needs pandas and matplotlib, and the Context tab needs plumb 0.3.

```bash
uv tool install --force .                   # from this repository: the plumb command
mkdir -p ~/.claude/skills
cp -R mods/dscern ~/.claude/skills/dscern   # loads in every new session
```

Start a new local session on your project in the Code tab and run `/dscern`. In a terminal,
`claude --plugin-dir mods/dscern` loads it for one session, with nothing to copy. To remove it, delete
`~/.claude/skills/dscern`.

dscern runs the `.venv/bin/python` in the project or the nearest folder above it, else `python3`. To
name another, run `/plugin configure dscern`.

## Good to know

- **Python runs as you, outside any sandbox.** Claude's runs go through Claude Code's normal
  permission check. What you type or press in the pane runs at once.
- **One thing runs at a time.** Stop interrupts it and keeps the variables; Restart Python clears them.
- **Claude can't see the plots,** only their titles and what the code printed.
- **Variables last as long as the session.** Closing it, or reloading the mod, ends Python.

## How it works

| File | What it does |
| --- | --- |
| `hooks/register.js` | the command, the `python` tool Claude calls, and the Python process |
| `hooks/views.js` | what each tab draws |
| `python/session.py` | the Python session: a JSON request per line in, a JSON reply per line out |
| `python/project.py` | the Context tab's data, from `plumb context --json` |

The two Python files know nothing about Claude Code, so another interface can use them as they are.

```bash
claude plugin validate mods/dscern           # Claude Code's own check of the code
node --test mods/dscern/tests/pane.test.mjs  # the pane and session, without Claude Code
uv run pytest tests/test_dscern.py           # the Python side
```
