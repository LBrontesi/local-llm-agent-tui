# qwen-agent-cli

A local AI agent with a simple **terminal interface** built on **Ollama** and
`qwen3.5:9b` Q4_K_M. The model gets a set of file/shell tools (each edit or
shell command is confirmed by you before it runs), streams its answer live, and
can run in a multi-agent loop (planner → editor → reviewer) for code changes.

## Features

- Streaming answer with optional reasoning output (`/think` toggles it)
- Tool-call logs and plain terminal diffs
- `[y/N]` confirmation before any file change
- Shell commands are proposed, never executed until you press `y`
- Sandbox: `edit_file`/`copy_file` can only write inside the project root
- `/code` multi-agent mode: planner → editor → reviewer (with revision rounds)
- `/plan` plan mode: the planner produces a plan; in code mode your next
  message executes it (planner skipped)
- Plain terminal prompts for slash commands (`/think`, `/code`, `/plan`, `/new`,
  `/exit`)

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (the dependency manager)
- Ollama running locally at `http://localhost:11434`

Install dependencies:

```bash
uv sync   # runtime deps + dev group (pytest) — all installed by default
```

> **Why uv?** Dependencies are declared in `pyproject.toml` (PEP 621, the
> Python standard format) and their exact versions are frozen in `uv.lock`
> (committed), so every machine installs the same versions.
> `requirements.txt` is gone — uv replaces it entirely.
>
> uv manages its own virtualenv inside the project (`.venv/`), so you never
> create/activate one by hand. Two ways to run commands:
> - `uv run <cmd>` — run inside the venv without activating it
> - `source .venv/bin/activate` — activate the venv once, then plain commands work
>
> uv is written in Rust, so installs/resolution are typically 10-100x faster
> than pip or Poetry. It can also manage Python versions itself
> (`uv python install 3.12`) if you ever need a specific one.

## Usage

```bash
uv run python agent_qwen.py
```

Optional environment variables:

| Variable          | Default                  | Purpose                        |
| ----------------- | ------------------------ | ------------------------------ |
| `AGENT_EDIT_ROOT` | the working directory    | Sandbox root for file writes   |
| `AGENT_DEBUG`     | off                      | Start with the full model trace enabled |

### Slash commands

| Command       | Description                                          |
| ------------- | ---------------------------------------------------- |
| `/think`      | Toggle Qwen thinking mode on or off                    |
| `/debug`      | Toggle the full model request/response trace         |
| `/code`       | Toggle the planner → editor → reviewer loop          |
| `/code on`    | Turn code mode on; a plan saved by plan mode is executed by your next message |
| `/plan`       | Toggle plan mode (planner only, stops after the plan) |
| `/new`        | Start a new session (resets all histories)           |
| `/exit`       | Quit the application                                 |

`/plan` and `/code` are mutually exclusive: turning one on turns the other off.

### Model trace debugging

Use `/debug` before sending a message, or start the app with tracing already
enabled:

```bash
AGENT_DEBUG=1 uv run python agent_qwen.py
```

The trace is printed in the terminal as plain text. For every model call
it shows the normalized request body (system prompt, conversation history,
model options, and a compact tool name/count summary), HTTP response metadata,
an Ollama stream summary, the assembled response and reasoning, tool arguments
and results, confirmation decisions, and multi-agent handoffs. Individual
response chunks and verbose tool schemas are not rendered, so the terminal stays
readable. Use `/think` to make Ollama generate reasoning text.

### Tools available to the model

| Tool               | Description                                        |
| ------------------ | -------------------------------------------------- |
| `get_current_time` | Current local time                                 |
| `read_file`        | Read a UTF-8 text file (optionally a line range)   |
| `list_files`       | List files and directories (dirs marked with `/`, optional recursive) |
| `grep`             | Regex search across files (skips `.git`, `.venv`, …) |
| `find_files`       | Find files by glob pattern (e.g. `test_*.py`)      |
| `load_skill`       | Load a Markdown skill from `./skills`              |
| `edit_file`        | Propose an edit (confirmed by the user, sandboxed) |
| `write_file`       | Create a new file (confirmed by the user, sandboxed; refuses existing files) |
| `copy_file`        | Copy a file into the sandbox (confirmed)           |
| `run_shell`        | Propose a shell command (confirmed by the user)    |
| `calculate`        | Safe arithmetic (AST-whitelisted, no `eval` abuse) |
| `save_note`        | Save a note to the local `notes.txt` (written immediately, no confirmation) |
| `read_notes`       | Read all saved notes from the local `notes.txt`    |
| `search_web`       | DuckDuckGo web search (no API key needed)          |

## Multi-agent code mode

`/code on` routes every request through three roles, each with its own
system prompt, tool set and history:

1. **planner** — analyzes the request. If no code change is needed it answers
   directly; otherwise it produces a step-by-step plan.
2. **editor** — implements the plan with `edit_file`/`write_file`/`copy_file`/
   `run_shell` (every change still confirmed by you at the terminal prompt).
3. **reviewer** — reads the changes, compares them with the plan and runs the
   tests. It ends with `APPROVED` or `REVISIONS_NEEDED`; feedback loops back
   to the editor (up to 2 revision rounds).

`/plan on` runs only the planner, saves the plan, and stops. Turning `/code on`
afterwards **arms** the saved plan; your next message hands it straight to the
editor (the planner is skipped), with your message prepended as an instruction
— so `/plan` → ask → `/code on` → "implement 6" goes directly to the editor.

## Safety model

- `edit_file`, `write_file` and `copy_file` **never write**: they return an
  `EditProposal` shown as a colored terminal diff. The file is written only
  after `y`. (`write_file` additionally refuses to touch existing files —
  modifying an existing file requires `edit_file`, which forces a read first.)
- All paths are resolved **before** the sandbox check; `..` cannot escape
  `EDIT_ROOT`.
- `run_shell` never executes: it returns a `ShellProposal` shown at the prompt.
  Execution happens only after confirmation.
- `calculate` parses the expression with `ast` and accepts only a strict
  whitelist of node types; `eval` runs with empty `__builtins__`.
- The only tool that writes without confirmation is `save_note` (a low-risk
  append to `EDIT_ROOT/notes.txt`).
- Ollama is accessed locally; no API key is required.

## Project layout

```
agent_qwen.py       Main application: Qwen agent and terminal CLI
tool.py             Shared Tool / ToolResult dataclasses
tools.py            The tools the model can call (file ops, shell, math, notes, skills)
search.py           DuckDuckGo search tool (HTML parser, no API key)
pyproject.toml      Dependencies + pytest config (replaces requirements.txt/pytest.ini)
uv.lock             Frozen exact dependency versions (commit this file)
skills/             Markdown skills loaded on demand (e.g. code-analysis)
tests/              pytest suite
```

## Tests

```bash
uv run pytest
```

The test suite repoints the sandbox (`AGENT_EDIT_ROOT`) to a temporary
directory so your real files are never touched.
