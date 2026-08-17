"""Same agent as agent_ds.py, but with a Textual TUI instead of a terminal loop.

This file is SELF-CONTAINED: it does not import agent_ds.py, so the two files can
drift independently. It reuses only the same underlying tools (tools.py,
search.py, tool.py) and duplicates the small amount of glue code (schema
building, the system prompt, the streaming chat call, the diff/confirm flow).

Why a TUI needs different code:
- A TUI owns the screen, so we can't just `print()` the streamed tokens. We
  accumulate them and push them into a RichLog widget (pre-rendered line
  strips, so a long conversation doesn't slow down the re-rendering).
- Textual runs an async event loop. The DeepSeek call (httpx, blocking) must run
  in a worker THREAD so it doesn't freeze the UI, and it updates the UI via
  `call_from_thread`.
- The "apply change?" confirmation, which was a plain `input("[y/N]")`, becomes
  a ModalScreen that blocks the worker thread until the user answers.

Features (full parity with agent_ds.py):
- streaming typewriter effect for the answer
- chain-of-thought printed dimmed when thinking is on (/variants selects the reasoning variant)
- tool-call logs shown in cyan
- colored diff + [y/N] confirmation for edit_file/copy_file
- exit/quit commands
"""

import os
import json
import difflib
import re
import threading
from pathlib import Path
from time import monotonic

import httpx

from rich.markup import escape
from rich.text import Text

from textual import work
from textual.app import App, ComposeResult
from textual.widgets import Header, Footer, Input, Static, OptionList, RichLog
from textual.widgets.option_list import Option
from textual.screen import ModalScreen
from textual.containers import Vertical, VerticalScroll

# Same tools as agent_ds.py.
from tools import (
    calculate,
    get_current_time,
    read_file,
    load_skill,
    list_files,
    grep,
    find_files,
    edit_file,
    write_file,
    copy_file,
    run_shell,
    execute_shell,
    save_note,
    read_notes,
    EditProposal,
    ShellProposal,
)
from search import search_tool
from tool import ToolResult

# Which backend serves the model:
# - "deepseek": the official API (API key required, has a `thinking` parameter).
# - "ollama": a local Ollama server (dummy key accepted; thinking is managed
#   through the model's chat-template "/no_think" directive instead).
PROVIDER = "ollama"

# The model name used by the backend. DeepSeek: "deepseek-v4-flash" is the
# fast/cheap V4 model, "deepseek-v4-pro" the higher-quality one. Ollama: the
# local tag (here: Qwen3.8-27B, UD-Q2_K_XL quant, context 2048, text-only).
MODEL = "qwen38-q2-text"

# Reasoning variants supported by DeepSeek V4. "off" = thinking disabled; the
# others enable thinking with the matching reasoning_effort (low/high/max).
# The current variant is chosen with the /variants command (arrow menu + Enter).
# With the Ollama backend, "off" sends /no_think and everything else just
# leaves the model's default thinking on (no effort levels exist locally).
REASONING_VARIANTS = ["off", "low", "high", "max"]
REASONING_VARIANT = "off"

# API key read from the environment. We do NOT hardcode secrets in the source.
# Ollama ignores the key, so any dummy value works; the default keeps the
# Authorization header well-formed without requiring a real secret.
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "ollama")
BASE_URL = "http://localhost:11434/v1/chat/completions"


# Map Python type hints to JSON schema types. DeepSeek needs an explicit JSON
# schema for every tool; we build it from the function signature + docstring.
_TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


def _json_schema_type(annotation) -> str:
    """Map a Python type hint to its JSON schema "type" name.

    Handles Optional hints like `int | None`: the None side only means "no
    value passed" (the parameter has a default), so we unwrap to the real
    type. Without this, `read_file(..., start_line: int | None)` would be
    advertised to the model as "string" instead of "integer".
    """
    origin = getattr(annotation, "__origin__", None)
    if origin is not None:  # e.g. `int | None` -> types.UnionType
        non_none = [a for a in annotation.__args__ if a is not type(None)]
        if len(non_none) == 1:
            annotation = non_none[0]
    return _TYPE_MAP.get(annotation, "string")


def _function_to_schema(fn) -> dict:
    """Build a DeepSeek/OpenAI tool schema from a plain Python function.

    DeepSeek (like OpenAI) does NOT introspect Python functions: it wants an
    EXPLICIT JSON schema for every tool. Here we build that schema from
    signature + docstring + type hints.

    - name + docstring       -> "name" + "description"
    - annotated params       -> "properties" (JSON schema)
    - params without default -> "required"
    """
    # inspect: standard library to read a function's signature at runtime
    # (parameter names, type hints, default values).
    import inspect

    sig = inspect.signature(fn)

    properties = {}
    required = []
    for param_name, param in sig.parameters.items():
        # param.annotation is the type hint (e.g. `str`, `float`); if missing we
        # fall back to "string" so the schema always stays valid.
        properties[param_name] = {
            "type": _json_schema_type(param.annotation),
            "description": "",
        }
        # Parameters without a default are required: we list them explicitly.
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    parameters = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required

    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": (inspect.getdoc(fn) or "").strip(),
            "parameters": parameters,
        },
    }


# Commands available when typing "/". Each entry is a (command, description)
# pair: the description is shown next to the command in the dropdown.
# - /variants: opens the menu to choose the reasoning variant.
# - /code:     toggles the 3-agent loop (planner/editor/reviewer) on/off.
# - /plan:     toggles plan mode (planner only, produces a plan and stops).
# - /exit:     quits the application.
# - /new:      starts a new session (resetting the conversation).
COMMANDS = [
    ("/variants", "choose reasoning variant"),
    ("/code", "toggle 3-agent loop (planner/editor/reviewer)"),
    ("/plan", "toggle plan mode (planner only)"),
    ("/exit", "quit the agent"),
    ("/new", "start a new session"),
]


def _available_tools(tools_schemas: list) -> str:
    """Build the "Available tools" block for the system prompt."""
    # `lines` is the list of block rows: it starts with the "Available tools:"
    # header and each loop iteration appends one row per tool.
    lines = ["Available tools:"]
    for schema in tools_schemas:
        # Each TOOLS entry is a dict in OpenAI format:
        #   {"type": "function", "function": {"name": ..., "description": ...}}
        # "function" holds the tool metadata the model needs.
        fn = schema["function"]
        name = fn["name"]
        # .strip() removes leading/trailing spaces; .split("\n")[0] keeps ONLY
        # the first docstring line (a short line reads better in the prompt).
        description = fn["description"].strip().split("\n")[0]
        lines.append(f"- {name}: {description}")
    # "\n".join(...) joins the rows with a newline: returns the block as ONE
    # multi-line string, ready to be inserted into the system prompt.
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# MULTI-AGENT CYCLE: chat (default) / planner -> editor -> reviewer (code mode)
# ---------------------------------------------------------------------------
# Instead of ONE big system prompt, each role has its own FOCUSED prompt, its
# own tool set and its own conversation history. The prompts are smaller, so
# the context sent per call is smaller, and each role only sees the tools it
# needs (planner: read-only; editor: write; reviewer: read + tests).
#
# Flow:
#   1. planner  analyzes the request. If NO code change is needed it answers
#               directly and ends with the marker NO_CHANGES_NEEDED (we stop).
#               Otherwise it produces a step-by-step plan.
#   2. editor   implements the plan (edit_file/write_file/copy_file/run_shell,
#               each still confirmed by the user via modal).
#   3. reviewer checks the changes against the plan and runs the tests. It ends
#               with APPROVED or REVISIONS_NEEDED. If revisions are needed the
#               feedback goes back to the editor (max 2 revision rounds).
#
# Each role's answer is streamed live with its own colored label.

AGENT_ROLES = {
    "chat": {
        # The DEFAULT mode: the old single-agent behavior. One system prompt,
        # ALL tools, no cycle. Used when code mode is OFF. label=None means no
        # colored role label is printed (it behaves like the original agent).
        "label": None,
        "color": None,
        "tools": [calculate, get_current_time, read_file, load_skill, list_files,
                  grep, find_files, edit_file, write_file, copy_file, run_shell,
                  save_note, read_notes, search_tool],
        "prompt": (
            "You are an expert coding assistant operating a coding agent harness. "
            "You help users by reading files, executing commands, editing code, and writing new files.\n\n"
            "{tools}\n\n"
            "Guidelines:\n"
            "- Be concise in your responses\n"
            "- Show file paths clearly when working with files\n\n"
            "Use the edit_file tool to modify files; the user will always confirm before changes are applied. "
            "Use the write_file tool to create NEW files (it refuses existing files). "
            "Use the run_shell tool to run shell commands (e.g. pytest to run the tests); the user will always confirm before the command is executed. "
            "The save_note and read_notes tools manage a local notes file (notes.txt): save_note writes "
            "immediately without confirmation, read_notes returns all saved notes. "
            "To modify a file outside the workspace, first copy_file it into the workspace, then edit_file the copy. "
            "Relative paths are resolved from the working directory. "
            "NEVER invent file content. If you need to modify a file you have not read yet, first call read_file to get its current content. "
            "Current working directory: {cwd}"
        ),
    },
    "planner": {
        "label": "Planner",
        "color": "magenta",
        "tools": [read_file, list_files, grep, find_files, load_skill, calculate, search_tool],
        "prompt": (
            "You are the PLANNER of a coding agent. Your job is to analyze the "
            "user's request.\n\n"
            "{tools}\n\n"
            "Rules:\n"
            "- If the request does NOT require changing any code or files, "
            "answer the user directly and end your answer with a line "
            "containing exactly NO_CHANGES_NEEDED.\n"
            "- Otherwise, study the relevant files with read_file/list_files, "
            "then produce a concrete step-by-step implementation plan. List the "
            "files to change and what to do in each. Do NOT edit anything.\n"
            "- Be concise.\n\n"
            "Working directory: {cwd}"
        ),
    },
    "editor": {
        "label": "Editor",
        "color": "cyan",
        "tools": [read_file, list_files, grep, find_files, load_skill, edit_file, write_file, copy_file, run_shell, calculate],
        "prompt": (
            "You are the EDITOR of a coding agent. Your job is to implement the "
            "plan given by the planner.\n\n"
            "{tools}\n\n"
            "Rules:\n"
            "- Read the files before editing them. NEVER invent file content.\n"
            "- Use edit_file to propose changes (the user confirms each one), "
            "write_file to create NEW files, and "
            "copy_file to bring files into the sandbox if needed.\n"
            "- Use run_shell only when needed (e.g. to run tests or builds); the "
            "user confirms every command.\n"
            "- After implementing, summarize what you changed, file by file.\n"
            "- Be concise.\n\n"
            "Working directory: {cwd}"
        ),
    },
    "reviewer": {
        "label": "Reviewer",
        "color": "yellow",
        "tools": [read_file, list_files, grep, find_files, calculate, run_shell],
        "prompt": (
            "You are the REVIEWER of a coding agent. Your job is to verify that "
            "the editor's changes match the plan and are correct.\n\n"
            "{tools}\n\n"
            "Rules:\n"
            "- Read the changed files and compare them against the plan.\n"
            "- Run the tests with run_shell (e.g. pytest) if relevant.\n"
            "- If everything is correct, end your answer with a line containing "
            "exactly APPROVED.\n"
            "- Otherwise, list the specific problems and end your answer with a "
            "line containing exactly REVISIONS_NEEDED.\n"
            "- Be concise.\n\n"
            "Working directory: {cwd}"
        ),
    },
}

# Markers the prompts mandate; the orchestration looks for them in the answers.
MARKER_NO_CHANGES = "NO_CHANGES_NEEDED"
MARKER_APPROVED = "APPROVED"
MARKER_REVISIONS = "REVISIONS_NEEDED"

# Max rounds of editor<->reviewer. The first pass is revision 0, so the loop
# runs at most REVISION_LIMIT + 1 times.
REVISION_LIMIT = 2


def _role_schemas(tool_items: list) -> list:
    """Build the OpenAI schema list for a role's tool list.

    The list can mix plain Python functions (converted via _function_to_schema)
    and Tool objects like search_tool (converted via to_schema).
    """
    schemas = []
    for item in tool_items:
        if callable(item):
            schemas.append(_function_to_schema(item))
        else:
            schemas.append(item.to_schema())
    return schemas


def _role_registry(tool_items: list) -> dict:
    """Build the name -> function lookup for a role's tool list."""
    registry = {}
    for item in tool_items:
        if callable(item):
            registry[item.__name__] = item
        else:
            registry[item.name] = item.func
    return registry


# Per-role schemas, registries and system messages, built once at startup.
ROLE_SCHEMAS = {role: _role_schemas(cfg["tools"]) for role, cfg in AGENT_ROLES.items()}
ROLE_REGISTRY = {role: _role_registry(cfg["tools"]) for role, cfg in AGENT_ROLES.items()}
ROLE_SYSTEM = {}
for _role, _cfg in AGENT_ROLES.items():
    ROLE_SYSTEM[_role] = {
        "role": "system",
        "content": _cfg["prompt"].format(
            tools=_available_tools(ROLE_SCHEMAS[_role]),
            cwd=Path.cwd(),
        ),
    }


def _chat(messages: list, tools: list, on_content=None, on_reasoning=None) -> dict:
    """Send the conversation to the model, stream the reply, return the message.

    `stream: True` makes the backend return a stream of chunks, one fragment
    per line. We accumulate the fragments into one complete message and return
    it in the non-streaming shape. The `on_content` / `on_reasoning` callbacks
    (if provided) receive each text fragment as it arrives, so the TUI can
    render the typewriter effect without print().

    DeepSeek speaks SSE ("data: {...}" lines) on its /chat/completions
    endpoint; Ollama's native /api/chat streams one bare JSON object per line
    and is the only endpoint that honors `think: false` (its OpenAI-compatible
    layer ignores the flag), so we pick the endpoint and the parser per
    PROVIDER. The returned message keeps the OpenAI shape either way.
    """
    body = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "stream": True,
    }
    if PROVIDER == "deepseek":
        url = BASE_URL
        # The `thinking` parameter turns the chain-of-thought on/off based on
        # the current reasoning variant: "off" disables it, the others
        # (low/high/max) enable it with the matching reasoning_effort. The
        # model returns its reasoning in the `reasoning_content` field when
        # thinking is active.
        if REASONING_VARIANT == "off":
            body["thinking"] = {"type": "disabled"}
        else:
            body["thinking"] = {"type": "enabled"}
            body["reasoning_effort"] = REASONING_VARIANT
    else:
        # Ollama native endpoint: `think: false` disables the chain-of-thought
        # (the local quant is slow enough without it); the other variants just
        # leave the default thinking on.
        url = BASE_URL.replace("/v1/chat/completions", "/api/chat")
        if REASONING_VARIANT == "off":
            body["think"] = False

    # Accumulators for the streamed fragments:
    content_parts = []      # text of the visible answer, joined at the end
    reasoning_parts = []    # chain-of-thought (thinking mode only)
    tool_calls = {}         # tool calls, buffered by "index"
    finish_reason = ""      # WHY the stream ended (e.g. "stop" or "length")
    # tool_calls is a dict keyed by index: a single reply can contain several
    # tool calls, and the arguments arrive in MULTIPLE chunks (name in one,
    # arguments split across others). We merge them by index and reassemble
    # them when the stream ends.

    # `httpx.stream` opens the connection without buffering the whole body, so
    # we read the reply line by line as it is generated. The `with` block
    # guarantees the connection is closed when reading ends.
    with httpx.stream(
        "POST",
        url,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=60,
    ) as response:
        # 4xx/5xx (bad key, rate limit, server errors...) -> raise an error with
        # the API's message instead of parsing garbage.
        response.raise_for_status()

        for line in response.iter_lines():
            if PROVIDER == "deepseek":
                # Each event is a "data: {...}" line; empty lines and
                # "data: [DONE]" (the end-of-stream marker) are skipped.
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    break
            else:
                # Ollama native stream: one bare JSON object per line.
                payload = line
                if not payload.strip():
                    continue

            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue

            if PROVIDER == "deepseek":
                delta = chunk["choices"][0].get("delta") or {}

                # --- Answer text ------------------------------------------
                # `delta.content` is a fragment: we store it and pass it to
                # the callback (if present) for the typewriter effect.
                if delta.get("content"):
                    content_parts.append(delta["content"])
                    if on_content:
                        on_content(delta["content"])

                # --- Chain-of-thought (thinking mode only) ----------------
                reasoning_frag = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning_frag:
                    reasoning_parts.append(reasoning_frag)
                    if on_reasoning:
                        on_reasoning(reasoning_frag)

                # --- Tool calls -------------------------------------------
                # A tool call arrives in fragments: the first chunk carries
                # `id` and `function.name`, the following ones pieces of
                # `arguments`. We merge them by `index` so multiple calls stay
                # separate.
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    entry = tool_calls.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    if tc.get("type"):
                        entry["type"] = tc["type"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

                # --- End-of-stream reason --------------------------------
                # The FINAL chunk carries finish_reason: "stop" = normal end,
                # "length" = the output hit the max-token limit and was
                # TRUNCATED (typical with reasoning=max, where the
                # chain-of-thought can eat the whole output budget before the
                # answer starts). We keep it so the caller can warn the user
                # instead of ending silently.
                if chunk["choices"][0].get("finish_reason"):
                    finish_reason = chunk["choices"][0]["finish_reason"]
            else:
                msg = chunk.get("message") or {}

                # --- Answer text ------------------------------------------
                if msg.get("content"):
                    content_parts.append(msg["content"])
                    if on_content:
                        on_content(msg["content"])

                # --- Chain-of-thought -------------------------------------
                # Ollama streams the CoT in `message.thinking` (one fragment
                # per token).
                if msg.get("thinking"):
                    reasoning_parts.append(msg["thinking"])
                    if on_reasoning:
                        on_reasoning(msg["thinking"])

                # --- Tool calls -------------------------------------------
                # Ollama sends each tool call as {id, function: {index, name,
                # arguments}}. `arguments` is already a decoded OBJECT (not a
                # JSON string), so we re-encode it to keep the OpenAI contract
                # used by the caller.
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    idx = fn.get("index", 0)
                    entry = tool_calls.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    args = fn.get("arguments")
                    if args is not None:
                        if isinstance(args, str):
                            entry["function"]["arguments"] += args
                        else:
                            entry["function"]["arguments"] += json.dumps(args, ensure_ascii=False)

                # --- End-of-stream reason --------------------------------
                # The chunk with `done: true` carries `done_reason`.
                if chunk.get("done"):
                    finish_reason = chunk.get("done_reason") or "stop"

    # Reassemble the fragments into the SAME shape the non-streaming API would
    # return (`choices[0].message`), so the rest of the loop doesn't change.
    # NOTE: finish_reason is NOT stored inside the message dict, because that
    # dict is appended to the history and re-sent to the API on later turns —
    # extra fields there could be rejected. The caller reads it from here only.
    # For the same reason, reasoning_content is stripped below: it's only
    # needed for live display (the on_reasoning callback already rendered it),
    # and the provider docs recommend NOT sending it back in history (at
    # reasoning=max one chain-of-thought can be tens of thousands of tokens).
    message = {
        "role": "assistant",
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
    }
    if tool_calls:
        # Restore the original order (by sorting on index).
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]

    # Strip the chain-of-thought before the message can reach history: it's
    # only needed for live display (the on_reasoning callback already rendered
    # it), and the provider docs recommend NOT sending reasoning_content back
    # in history (at reasoning=max one chain-of-thought can be tens of
    # thousands of tokens).
    message.pop("reasoning_content", None)

    return message, finish_reason


# Matches a unified-diff hunk header like "@@ -12,6 +12,7 @@":
# the two numbers are the OLD-file line number and the NEW-file line number
# where this hunk starts. We track them as we walk the diff so every +/- line
# can be annotated with its real file line number.
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _render_diff(proposal: EditProposal) -> tuple[str, int, int]:
    """Render a proposal's unified diff as Rich-markup colored text for the modal.

    Returns (colored_text, added_lines, removed_lines):
    - colored_text: the diff with each added/removed line prefixed by its
      file line number (e.g. " 12 +print(x)"), colored as before: cyan
      headers, green additions, red removals.
    - added/removed counts, used by the modal's stats line.

    NB: we do NOT use ANSI codes here. Textual's Static widgets render with
    markup=True, so we use Rich tags ([green], [red], [cyan]) and, crucially,
    `escape()` on the content: if the edited file contains a literal "[" or "]"
    character, without escape Rich would mistake it for a markup tag and crash
    with MarkupError (that's the bug that occurred).
    """
    diff_lines = list(difflib.unified_diff(
        proposal.old_content.splitlines(keepends=True),
        proposal.new_content.splitlines(keepends=True),
        fromfile=proposal.path,
        tofile=proposal.path,
    ))

    colored = []
    added = removed = 0
    old_no = new_no = None  # current line numbers in the old/new file
    for line in diff_lines:
        # escape() makes any literal [ ] in the file text harmless.
        escaped = escape(line)
        # File headers (--- / +++) and hunk headers (@@): cyan. A hunk header
        # also resets old_no/new_no to the numbers where the hunk starts.
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            m = _HUNK_RE.match(line)
            if m:
                old_no, new_no = int(m.group(1)), int(m.group(2))
            colored.append(f"[cyan]{escaped}[/cyan]")
        elif line.startswith("-"):
            # Line removed in the new version: red, with its old-file number.
            num = f"{old_no:>4}" if old_no is not None else "    "
            if old_no is not None:
                old_no += 1
            removed += 1
            colored.append(f"[red]{num} -{escape(line[1:])}[/red]")
        elif line.startswith("+"):
            # Line added in the new version: green, with its new-file number.
            num = f"{new_no:>4}" if new_no is not None else "    "
            if new_no is not None:
                new_no += 1
            added += 1
            colored.append(f"[green]{num} +{escape(line[1:])}[/green]")
        else:
            # Unchanged context lines: no color, no number (just spacing).
            # Context lines still occupy a position in BOTH files, so both
            # counters advance (otherwise the numbers would drift).
            if old_no is not None:
                old_no += 1
            if new_no is not None:
                new_no += 1
            colored.append(f"     {escaped}")
    return "".join(colored), added, removed


def _build_editor_input(plan: str, user_request: str | None = None) -> str:
    """Build the editor's first input from a plan (and the original request).

    The user's message comes FIRST (when present) so the editor sees the
    original instruction before the plan it must follow; an empty request is
    omitted. Used by _execute_plan for the first editor round (a saved plan
    executed via /code on has no user request and gets plan-only input).
    """
    if user_request:
        return f"User request:\n{user_request}\n\nPlan:\n{plan}"
    return f"Plan:\n{plan}"


class ConfirmModal(ModalScreen):
    """Modal that shows a colored diff and waits for an explicit y/n answer.

    Improvement over the old version: the modal is now a framed, centered box
    with a badge + stats line (line counts, bytes, new-file detection), the
    diff shows real line numbers, and ONLY y/n/esc answer the modal — every
    other key is ignored (with a bell). The old "any key = no" behavior made
    accidental keystrokes silently cancel the model's proposed change.
    """

    def __init__(self, proposal: EditProposal, action: str, on_answer):
        super().__init__()
        self.proposal = proposal
        self.action = action  # "edit_file" or "copy_file" (for the badge)
        self.on_answer = on_answer

    def _badge_and_stats(self, added: int, removed: int) -> tuple[str, str]:
        """Build the badge (EDIT / COPY / NEW FILE) and the stats line.

        Returns (badge_markup, stats_markup); both are Safe to embed in Rich
        markup (numbers and sizes only, no user content).
        """
        new_bytes = len(self.proposal.new_content.encode("utf-8"))
        if self.action == "copy_file":
            # copy_file proposals always carry old_content == "" (see tools.py):
            # the distinction is the tool name, which we receive as `action`.
            badge = "[b cyan]COPY[/b cyan]"
            stats = f"{new_bytes} bytes to copy into the sandbox"
        elif not self.proposal.old_content.strip():
            badge = "[b green]NEW FILE[/b green]"
            stats = f"new file  •  {len(self.proposal.new_content.splitlines())} lines  •  {new_bytes} bytes"
        else:
            badge = "[b cyan]EDIT[/b cyan]"
            old_bytes = len(self.proposal.old_content.encode("utf-8"))
            stats = (
                f"[green]+{added}[/green] [red]-{removed}[/red]  •  "
                f"{old_bytes} B -> {new_bytes} B"
            )
        return badge, stats

    def compose(self) -> ComposeResult:
        body, added, removed = _render_diff(self.proposal)
        badge, stats = self._badge_and_stats(added, removed)
        with Vertical(id="modal-wrap"):
            with Vertical(id="modal-box"):
                # escape() on the path too: if it contains literal "[" or "]",
                # the Static widget (markup=True) crashes with MarkupError.
                yield Static(f"{badge}  {escape(self.proposal.path)}", id="modal-title")
                yield Static(stats, id="modal-stats")
                with VerticalScroll():
                    yield Static(body, id="modal-body")
                # No literal square brackets here: bare "[y]" would be read by
                # Rich as an (unknown) markup tag. So we write "y = ...".
                yield Static(
                    "[b]y[/b] apply   [b]n[/b]/[b]esc[/b] cancel   (any other key is ignored)",
                    id="modal-prompt",
                )

    def on_key(self, event) -> None:
        # Explicit answers only: y = yes; n, esc or ctrl+c = no (safe default).
        # Any other key is ignored (and beeps), instead of silently cancelling.
        if event.key in {"y", "Y"}:
            self.dismiss(True)
        elif event.key in {"n", "N", "escape", "ctrl+c"}:
            self.dismiss(False)
        else:
            self.app.bell()


class ShellModal(ModalScreen):
    """Modal that shows a shell command and waits for an explicit y/n answer.

    Like ConfirmModal, but for run_shell proposals: the command is NOT executed
    until the user answers "y" (safe default = no). Also framed + centered,
    with the timeout shown and the same explicit y/n/esc key handling.
    """

    def __init__(self, proposal: ShellProposal, on_answer):
        super().__init__()
        self.proposal = proposal
        self.on_answer = on_answer

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-wrap"):
            with Vertical(id="modal-box"):
                yield Static("[b yellow]SHELL[/b yellow]  proposed command", id="modal-title")
                yield Static(
                    f"timeout: {self.proposal.timeout}s  •  runs with your user privileges",
                    id="modal-stats",
                )
                with VerticalScroll():
                    # escape() for the same reason as the diff: if the command
                    # contains literal "[" or "]", without escape Rich would
                    # read them as markup. The "$ " prefix marks it as a shell
                    # command; note it is a valid Rich tag, not user content.
                    yield Static(
                        f"[b yellow]$ [/b yellow]{escape(self.proposal.command)}",
                        id="modal-body",
                    )
                yield Static(
                    "[b]y[/b] run   [b]n[/b]/[b]esc[/b] cancel   (any other key is ignored)",
                    id="modal-prompt",
                )

    def on_key(self, event) -> None:
        # Same explicit key handling as ConfirmModal (see its docstring).
        if event.key in {"y", "Y"}:
            self.dismiss(True)
        elif event.key in {"n", "N", "escape", "ctrl+c"}:
            self.dismiss(False)
        else:
            self.app.bell()


class AgentApp(App):
    """The Textual application: chat log + input, running the agent loop."""
    # CSS: controls the widgets' look and LAYOUT. The chat is a RichLog widget
    # that takes ALL the remaining space (height: 1fr) and scrolls internally
    # when the conversation grows; auto_scroll keeps the newest text visible.
    CSS = """
    #modal-wrap { align: center middle; }
    #modal-box {
        width: 88%; max-width: 140;
        height: 88%; max-height: 45;
        border: round $primary 70%;
        background: $surface;
        padding: 1 2;
    }
    #modal-title { text-style: bold; color: $accent; margin-bottom: 1; }
    #modal-stats { color: $text-muted; margin-bottom: 1; }
    #modal-body { border: round $panel; padding: 0 1; }
    #modal-box VerticalScroll { height: 1fr; }
    #modal-prompt { color: $warning; margin-top: 1; text-style: bold; }
    #chat { height: 1fr; padding: 0 2; scrollbar-size: 1 2; scrollbar-color: $primary 40%; }
    #command-menu { display: none; height: auto; max-height: 5; margin: 0 2; border: round $primary 40%; padding: 0 1; }
    Input:focus { border: tall $accent 60%; background: $boost; }
    """

    def compose(self) -> ComposeResult:
        # compose() defines the interface STRUCTURE, top to bottom:
        #   Header    -> top bar (title, clock, reasoning status)
        #   RichLog   -> scrollable log holding the WHOLE conversation: text
        #                streams inline, right after the last message, and the
        #                log auto-scrolls downward.
        #   OptionList -> the "/" command dropdown, hidden until needed
        #   Input     -> the bottom row where the user types
        #   Footer    -> bottom bar with commands/help
        yield Header(show_clock=True)
        yield RichLog(id="chat", wrap=True, min_width=1)
        yield OptionList(id="command-menu")
        yield Input(placeholder="Type a message or / for commands", id="input")
        yield Footer()

    def on_mount(self) -> None:
        # on_mount runs once, when the app is ready: we set the title and
        # subtitle (thinking status) and the empty conversation text.
        self.title = f"DeepSeek agent ({MODEL})"
        # Model content is appended to the stream buffer as rich.text.Text with
        # an explicit style (never a markup STRING), so literal [ ] in the
        # model's text can never be mis-parsed as markup tags (the color-leak
        # bug in the screenshots).
        self._reasoning_started = False
        self._content_started = False
        self._suppress_menu = False
        # Throttling: the current streaming line is re-rendered at most once
        # every _render_interval seconds. _render_pending is True when a render
        # is already scheduled and we're just accumulating text in the meantime.
        self._render_interval = 1 / 30  # ~33 ms -> up to ~30 fps
        self._render_pending = False
        # Streaming state: _stream_text accumulates the fragments of the line
        # currently being streamed (reasoning + answer); _stream_line_start is
        # the index in the RichLog where that line begins, so the renderer can
        # replace ONLY that trailing line instead of the whole history.
        self._stream_text = None
        self._stream_line_start = None
        # Live speed stats for the header readout (tk/s + elapsed): t0 marks the
        # start of the current stream, chars counts the streamed characters,
        # _last_status_update throttles the subtitle updates (~4 Hz).
        self._stream_t0 = None
        self._stream_chars = 0
        self._last_status_update = 0.0
        # Dropdown menu mode: "commands" (the "/" command list) or "variants"
        # (the reasoning-variant list opened by /variants).
        self._menu_mode = "commands"
        # Two MUTUALLY EXCLUSIVE toggles, both OFF by default (the base is chat):
        #   - code_mode:  when ON, every request goes through the multi-agent
        #                 cycle planner -> editor -> reviewer;
        #   - plan_mode:  when ON, only the planner runs (read-only tools):
        #                 it produces a plan and stops, saved in _last_plan.
        # Turning one ON automatically turns the other OFF (see _toggle_code /
        # _toggle_plan): there is no "both ON" state anymore, because it used to
        # silently route messages to the planner while the user thought they
        # were in code mode.
        self._code_mode = False
        self._plan_mode = False
        # The plan saved by plan mode. Consumed by the code-mode branch of
        # run_turn on the NEXT user message (planner skipped, editor starts
        # directly with the saved plan + that message).
        self._last_plan = None
        # Per-role conversation histories: each of chat/planner/editor/reviewer
        # keeps its OWN context (own system message + own tools), so prompts stay
        # small.
        self._role_messages = {role: [dict(ROLE_SYSTEM[role])] for role in AGENT_ROLES}
        # Set the reasoning-variant signal (subtitle + input placeholder).
        self._update_reasoning_signal()
        if not API_KEY:
            # Without a key we can't call the API: flag it in red.
            self._log("[red]DEEPSEEK_API_KEY not set. Export it before starting.[/red]")
            return
        self._log("[bold #7fae7f]DeepSeek agent ready[/bold #7fae7f]")
        self._log(f"[dim]Model: {MODEL} · reasoning: {REASONING_VARIANT}[/dim]")
        self._log("[dim]Commands: /variants (reasoning) · /new (new session) · /exit (quit)[/dim]")
        # Put focus on the input row: the user can type right away.
        self.query_one("#input", Input).focus()

    # --- UI helpers (called on the event-loop thread) ----------------------

    def _chat_log(self) -> RichLog:
        # The single RichLog widget that holds the whole conversation.
        return self.query_one("#chat", RichLog)

    def _append_plain(self, text: str, style=None) -> None:
        # Append MODEL CONTENT (reasoning or answer) to the CURRENT STREAMING
        # line with an explicit style. NB: NO markup parsing here — the text is
        # appended as-is, so literal "[" or "]" in the model's output can never
        # be confused with Rich tags (that confusion is exactly what made whole
        # answers render in the blue italic thinking style). style=None =
        # default color for the answer.
        if self._stream_text is None:
            self._stream_text = Text()
            self._stream_line_start = len(self._chat_log().lines)
        self._stream_text.append(text, style=style)
        # Speed stats: first fragment starts the clock, every fragment counts.
        if self._stream_t0 is None:
            self._stream_t0 = monotonic()
            self._stream_chars = 0
        self._stream_chars += len(text)
        self._update_stream_status()
        self._schedule_stream_render()

    def _schedule_stream_render(self) -> None:
        # Throttling: streamed fragments arrive in bursts (tens per second).
        # Re-rendering per fragment would be wasteful, so we re-render the
        # streaming line at most once every _render_interval (~30 fps).
        if not self._render_pending:
            self._render_pending = True
            # set_timer schedules _render_stream_line on the event loop after
            # the delay; it fires once, at most _render_interval seconds later.
            self.set_timer(self._render_interval, self._render_stream_line)

    def _render_stream_line(self, force: bool = False) -> None:
        # Re-render ONLY the trailing streaming line: replace the strips the
        # current line produced so far with a fresh render of the accumulated
        # text. The rest of the history is untouched pre-rendered strips, so
        # this stays fast even when the conversation is very long. That's the
        # fix for the "tokens/s keeps dropping as the answer grows" symptom:
        # the old code re-rendered the WHOLE growing Text every frame (the
        # cost per frame grew with the total length); RichLog renders each
        # line once and repaints by cropping cached strips.
        self._render_pending = False
        if self._stream_text is None:
            return
        log = self._chat_log()
        if not log._size_known:
            # No width yet (first mount): fragments keep accumulating in the
            # buffer; a forced render (turn end) writes the finished text.
            if force:
                log.write(self._stream_text, scroll_end=True)
            return
        start = self._stream_line_start
        if start is not None and start < len(log.lines):
            del log.lines[start:]
        # The replaced strips are cached per line: drop the cache so the
        # repaint re-crops the new content instead of showing the stale one.
        log._line_cache.clear()
        log.write(self._stream_text, scroll_end=True)

    def _update_stream_status(self) -> None:
        # Live speed readout in the header subtitle while streaming (● = model
        # is generating): "reasoning: off · ● 43 tk/s · 12s". Throttled to ~4 Hz
        # so the Header doesn't re-render on every fragment. Tokens are
        # estimated as chars/4 (standard approximation).
        if self._stream_t0 is None:
            return
        now = monotonic()
        if now - self._last_status_update < 0.25:
            return
        self._last_status_update = now
        elapsed = now - self._stream_t0
        rate = (self._stream_chars / 4) / max(elapsed, 0.25)
        self.sub_title = f"reasoning: {REASONING_VARIANT} · ● {rate:.0f} tk/s · {elapsed:.0f}s"

    def _force_render(self) -> None:
        # Render the streaming line immediately (used at turn boundaries, e.g.
        # when input is re-enabled): if a render was already scheduled, replace
        # it with this immediate one.
        self._render_stream_line(force=True)

    def _log(self, text: str) -> None:
        # Append a full line (a user message, a status line, ...). RichLog
        # pre-renders each write ONCE into cached strips: repainting only
        # crops the visible lines, so the cost stays flat no matter how long
        # the conversation gets.
        self._chat_log().write(Text.from_markup(text), scroll_end=True)

    def _log_stream(self, text: str) -> None:
        # Append a streamed answer fragment inline (no newline) for the typewriter
        # effect, in the DEFAULT color (plain).
        #
        # If reasoning (chain-of-thought) came before this fragment and the real
        # content hasn't started yet, insert a blank line: so the thinking and
        # the final answer don't stay glued to the same line.
        if self._reasoning_started and not self._content_started:
            self._append_plain("\n\n")
            self._content_started = True
        self._append_plain(text)

    def _log_reasoning(self, text: str) -> None:
        # Chain-of-thought arrives in reasoning_content. We distinguish it from
        # the real answer text with an italic style + muted blue color, and we
        # precede it once with a "Thinking:" label so it's clear this is NOT the
        # final message. The label is our markup (safe); the reasoning TEXT is
        # appended plain with an explicit style (no markup parsing).
        if not self._reasoning_started:
            if self._stream_text is None:
                self._stream_text = Text()
                self._stream_text.append(
                    Text.from_markup("[italic #6f8fae]Thinking:[/italic #6f8fae]\n")
                )
                self._stream_line_start = len(self._chat_log().lines)
            self._reasoning_started = True
        self._append_plain(text, style="italic #6f8fae")

    def _flush_stream(self) -> None:
        # Called when the model stops streaming (final answer or before tool
        # calls): render the accumulated streaming line immediately (in case a
        # throttled render is still pending), then close the stream buffer.
        # RichLog writes always start on their own row, so no newline is needed.
        if self._stream_text is not None:
            self._render_stream_line(force=True)
            self._stream_text = None
            self._stream_line_start = None
        # Close the speed stats: keep the FINAL rate visible in the header
        # (no ●) so the user can compare it with the streaming values.
        if self._stream_t0 is not None:
            elapsed = monotonic() - self._stream_t0
            # Clamp tiny elapsed values: on a very short burst (<0.25s) the raw
            # rate would be absurd (e.g. 148252 tk/s). 0.25s is also the
            # throttle window used by _update_stream_status, so this matches it.
            rate = (self._stream_chars / 4) / max(elapsed, 0.25)
            self.sub_title = f"reasoning: {REASONING_VARIANT} · {rate:.0f} tk/s · {elapsed:.0f}s"
            self._stream_t0 = None
            self._stream_chars = 0
            self._last_status_update = 0.0
        self._reasoning_started = False
        self._content_started = False

    def _log_tool(self, text: str) -> None:
        # Tool logs are OUR formatted text (cyan), safe as markup.
        self._log(f"[cyan]{escape(text)}[/cyan]")

    # --- Input handling ----------------------------------------------------

    def on_input_submitted(self, event: Input.Submitted) -> None:
        # This handler fires when the user presses Enter in the input row.
        text = event.value.strip()
        menu = self.query_one("#command-menu", OptionList)

        # If a menu is open, Enter ACTIVATES the highlighted option instead of
        # sending the text as a message. The behavior depends on the menu mode:
        #  - "variants": apply the chosen reasoning variant;
        #  - "commands": run the highlighted "/" command (e.g. /exit, /new).
        if menu.display and menu.option_count > 0:
            option = menu.get_option_at_index(menu.highlighted)
            if self._menu_mode == "variants":
                self._apply_variant(option.id)
            else:
                self._activate_command(option.id)
            return

        event.input.value = ""

        if self._execute_command(text):
            return

        # Normal message: show it in green, disable the input (to prevent other
        # submits during the turn) and start the turn. escape() makes literal
        # "[" / "]" in the user text harmless for the Rich markup parser.
        self._log(f"[bold green]You:[/bold green] {escape(text)}")
        self.query_one("#input", Input).disabled = True
        self.run_turn(text)

    def _execute_command(self, text: str) -> bool:
        """Run a "/" command if the text is one of the known ones.

        Returns True if the text was a command (and was therefore executed),
        False if it's a normal message. Used both by direct Enter and by menu
        option activation.
        """
        t = text.lower()
        if t in {"exit", "/exit"}:
            self.exit()
            return True
        if t in {"/code", "/code on", "/code off"}:
            self._toggle_code(t)
            return True
        if t in {"/plan", "/plan on", "/plan off"}:
            self._toggle_plan(t)
            return True
        if t == "/variants":
            self._open_variants_menu()
            return True
        if t == "/new":
            self._new_session()
            return True
        return False

    def _toggle_code(self, text: str) -> None:
        # /code toggles the 3-agent loop; /code on and /code off set it
        # explicitly. The two modes are MUTUALLY EXCLUSIVE: turning code mode
        # ON turns plan mode OFF (so a leftover plan toggle cannot silently
        # steal the next message away from the code-mode cycle).
        if text == "/code":
            self._code_mode = not self._code_mode
        else:
            self._code_mode = text == "/code on"
        if self._code_mode and self._plan_mode:
            self._plan_mode = False
            self._log("[dim]Plan mode: OFF[/dim]")
        self._update_reasoning_signal()
        state = "ON" if self._code_mode else "OFF"
        self._log(f"[dim]Code mode (3-agent loop): {state}[/dim]")

        # /code on with a saved plan: we do NOT execute it here. The plan stays
        # pending and the NEXT user message hands it straight to the editor
        # (planner skipped). Announcing it tells the user what their next
        # message will trigger.
        if self._code_mode and self._last_plan:
            self._log(
                "[dim]Saved plan ready — send your message to execute it (planner skipped).[/dim]"
            )

    def _toggle_plan(self, text: str) -> None:
        # /plan toggles plan mode; /plan on and /plan off set it explicitly.
        # Plan mode ON = only the planner runs (read-only tools), produces a
        # plan and stops. The plan is saved in _last_plan and executed by the
        # code-mode cycle on the NEXT user message (planner skipped). Mirror of
        # _toggle_code: turning plan mode ON turns code mode OFF.
        if text == "/plan":
            self._plan_mode = not self._plan_mode
        else:
            self._plan_mode = text == "/plan on"
        if self._plan_mode and self._code_mode:
            self._code_mode = False
            self._log("[dim]Code mode (3-agent loop): OFF[/dim]")
        self._update_reasoning_signal()
        state = "ON" if self._plan_mode else "OFF"
        self._log(f"[dim]Plan mode: {state}[/dim]")

    def _activate_command(self, command: str) -> None:
        # Activates the command chosen from the command menu: clears the input
        # (which only held the partial text "/e" etc.), hides the menu and runs it.
        inp = self.query_one("#input", Input)
        # The flag prevents on_input_changed from reopening the menu when we
        # clear the input below.
        self._suppress_menu = True
        inp.value = ""
        self.query_one("#command-menu", OptionList).display = False
        inp.focus()
        self._execute_command(command)

    # --- Reasoning variant menu ---------------------------------------------
    #
    # /variants opens a dropdown menu with REASONING_VARIANTS. It's selected with
    # the up/down arrows and Enter, reusing the same OptionList as the commands.

    def _open_variants_menu(self) -> None:
        # Populates the menu with the variants and switches to "variants" mode.
        menu = self.query_one("#command-menu", OptionList)
        inp = self.query_one("#input", Input)
        self._suppress_menu = True
        inp.value = ""
        self._menu_mode = "variants"
        menu.clear_options()
        # The option id is the variant name; the current one is marked.
        menu.add_options([
            Option(
                f"{v}  [dim]{'— current' if v == REASONING_VARIANT else ''}[/dim]",
                id=v,
            )
            for v in REASONING_VARIANTS
        ])
        menu.display = True
        # Highlight the currently active variant.
        menu.highlighted = REASONING_VARIANTS.index(REASONING_VARIANT)
        inp.focus()

    def _apply_variant(self, variant: str) -> None:
        # Applies the chosen variant: updates the module-level variable (read by
        # _chat), hides the menu, returns to "commands" mode and updates the
        # visual signals.
        global REASONING_VARIANT
        REASONING_VARIANT = variant
        self._menu_mode = "commands"
        self._suppress_menu = True
        inp = self.query_one("#input", Input)
        inp.value = ""
        self.query_one("#command-menu", OptionList).display = False
        inp.focus()
        self._update_reasoning_signal()
        self._log(f"[dim]Reasoning: {REASONING_VARIANT}[/dim]")

    def on_key(self, event) -> None:
        # Key handling when a dropdown menu is open:
        # - up/down arrows move the highlight in the list;
        # - ESC closes the menu (and restores "commands" mode if the variants
        #   menu was open).
        menu = self.query_one("#command-menu", OptionList)
        if not menu.display:
            return
        if event.key == "down":
            menu.action_cursor_down()
            event.stop()
        elif event.key == "up":
            menu.action_cursor_up()
            event.stop()
        elif event.key == "escape":
            menu.display = False
            self._menu_mode = "commands"
            event.stop()

    def _update_reasoning_signal(self) -> None:
        # Signals the reasoning variant AND the agent mode in TWO places: in the
        # top subtitle and in the input placeholder, so both are always visible
        # while typing. The mode is derived from the two toggles, which are
        # mutually exclusive (turning one ON turns the other OFF), and the
        # base is chat when both are off.
        if self._plan_mode:
            mode = "plan"
        elif self._code_mode:
            mode = "code"
        else:
            mode = "chat"
        self.sub_title = f"reasoning: {REASONING_VARIANT} | mode: {mode}"
        inp = self.query_one("#input", Input)
        if REASONING_VARIANT == "off":
            inp.placeholder = "Type a message or / for commands"
        else:
            inp.placeholder = f"reasoning {REASONING_VARIANT} — type or /variants to change it"

    def _new_session(self) -> None:
        # /new resets the conversation: back to just the system message, and
        # clears the whole chat text, the streaming flags, the saved plan and
        # ALL role histories (chat/planner/editor/reviewer start fresh).
        self._role_messages = {role: [dict(ROLE_SYSTEM[role])] for role in AGENT_ROLES}
        self._last_plan = None
        self._chat_log().clear()
        self._stream_text = None
        self._stream_line_start = None
        self._reasoning_started = False
        self._content_started = False
        self._log("[dim]New session started.[/dim]")

    # --- Slash-command dropdown --------------------------------------------
    #
    # When the user types "/" we show an OptionList with the commands matching
    # the text typed so far, each with its description. Selecting one fills the
    # input row with that command (then the user presses Enter to run it).

    def on_input_changed(self, event: Input.Changed) -> None:
        """Show/hide the command menu based on the current input value."""
        menu = self.query_one("#command-menu", OptionList)
        value = event.value

        # In "variants" mode the variants menu is already open and must NOT be
        # re-filtered based on what the user types: ignore the input change (the
        # variants are chosen only with arrows + Enter).
        if self._menu_mode == "variants":
            return

        # If we're filling the row from a menu selection, don't re-show the
        # dropdown (avoids the loop: select -> value -> changed).
        if self._suppress_menu:
            self._suppress_menu = False
            menu.display = False
            return

        # The dropdown is only relevant if the text starts with "/".
        if not value.startswith("/"):
            menu.display = False
            return

        # Filter the commands that start with the typed text (e.g. "/e" -> /exit).
        matches = [(cmd, desc) for cmd, desc in COMMANDS if cmd.startswith(value)]

        if matches:
            menu.clear_options()
            # Show "command — description" in each entry, with the description
            # in gray (dim). The entry's `id` is just the command, so on selection
            # we fill the input with "/exit" and not with the description.
            menu.add_options([
                Option(f"{cmd}  [dim]— {desc}[/dim]", id=cmd)
                for cmd, desc in matches
            ])
            menu.display = True
            # Select the first entry so Enter accepts it immediately.
            menu.highlighted = 0
        else:
            menu.display = False

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        # Fires when the user CLICKS a menu entry with the mouse (with the
        # keyboard the activation goes through on_input_submitted). The behavior
        # depends on the mode: variants -> apply; commands -> run.
        if self._menu_mode == "variants":
            self._apply_variant(event.option.id)
        else:
            self._activate_command(event.option.id)

    # --- The agent turn (runs in a worker thread) --------------------------
    #
    # WHY A SEPARATE THREAD?
    # Textual runs on an async event loop: if we called the DeepSeek API
    # (httpx, BLOCKING) directly on the event loop, the whole UI would freeze
    # for the entire duration of the request. `@work(thread=True)` runs run_turn
    # in a worker thread: the UI stays responsive, and the thread updates the
    # widgets via `self.call_from_thread(...)`, which "bounces" the call onto
    # the event loop in a thread-safe way.

    @work(thread=True)
    def run_turn(self, user_text: str) -> None:
        """Run one turn, based on the two mutually exclusive toggles.

        - base (both toggles off): the single "chat" role with the old general
          system prompt and ALL tools — the original behavior, one call per
          message.
        - plan mode ON (/plan): only the planner (read-only tools). It produces
          a plan and STOPS — nothing is written. The plan is saved in
          _last_plan; the next code-mode message executes it (planner skipped).
        - code mode ON (/code): the multi-agent cycle planner -> editor ->
          reviewer. If a plan was saved by plan mode, the planner is skipped
          and the editor starts directly with the saved plan + this message.
          Otherwise the planner analyzes the request; if no code change is
          needed it answers directly (marker NO_CHANGES_NEEDED) and the cycle
          stops. Otherwise the plan goes to the editor, which implements it,
          and then to the reviewer, which verifies (reads files, runs tests)
          and either approves (marker APPROVED) or sends the editor back for
          fixes (marker REVISIONS_NEEDED), up to REVISION_LIMIT times.
        """
        if self._plan_mode:
            # Plan mode: planner only (read-only tools), then STOP. The plan is
            # saved so the next code-mode message can execute it without
            # re-planning.
            plan = self._run_agent_turn("planner", user_text)
            if MARKER_NO_CHANGES in plan:
                self.call_from_thread(self._enable_input)
                return
            self._last_plan = plan
            self.call_from_thread(
                self._log,
                "[dim]Plan ready. Run /code on, then send your message to execute it.[/dim]",
            )
            self.call_from_thread(self._enable_input)
            return

        if self._code_mode:
            # Code mode: the multi-agent cycle. If a plan was saved by plan
            # mode, skip the planner entirely: hand the saved plan + this
            # message straight to the editor (the user already planned).
            if self._last_plan is not None:
                plan = self._last_plan
                self._last_plan = None
                self._execute_plan(plan, user_text)
                return
            # No saved plan: normal cycle, planner first.
            plan = self._run_agent_turn("planner", user_text)
            if MARKER_NO_CHANGES in plan:
                self.call_from_thread(self._enable_input)
                return
            self._execute_plan(plan, user_text)
            return

        # Base: behave like the original single agent.
        self._run_agent_turn("chat", user_text)
        self.call_from_thread(self._enable_input)

    @work(thread=True)
    def _execute_plan(self, plan: str, user_request: str | None = None) -> None:
        """Editor -> reviewer cycle for a given plan (worker thread).

        Runs the editor on the plan, then the reviewer; the reviewer's feedback
        goes back to the editor up to REVISION_LIMIT times. Re-enables the input
        at the end. `user_request` (the original message, when available) is
        prepended to the editor's first input AND kept in every revision
        handoff, so the editor never loses the original instruction (e.g.
        "implement 6").
        """
        # A dim rule separates each role's block so the multi-agent flow reads
        # like distinct sections instead of one continuous stream.
        editor_input = _build_editor_input(plan, user_request)
        approved = False
        for revision in range(REVISION_LIMIT + 1):
            if revision > 0:
                self.call_from_thread(
                    self._log,
                    f"[dim]--- Revisione {revision} ---[/dim]",
                )
            self.call_from_thread(self._log, "[dim]─" * 32 + "[/dim]")
            editor_out = self._run_agent_turn("editor", editor_input)
            self.call_from_thread(self._log, "[dim]─" * 32 + "[/dim]")
            verdict = self._run_agent_turn(
                "reviewer",
                f"Plan:\n{plan}\n\nEditor changes:\n{editor_out}",
            )
            if MARKER_APPROVED in verdict:
                approved = True
                break
            # Reviewer wants fixes: feed its feedback back to the editor.
            # The user's original request is re-prepended so it survives every
            # revision round (the editor must keep honoring "implement 6").
            editor_input = (
                (f"User request:\n{user_request}\n\n" if user_request else "")
                + f"Plan:\n{plan}\n\n"
                + f"Editor changes:\n{editor_out}\n\n"
                + f"Reviewer feedback:\n{verdict}\n\n"
                + "Fix the issues above."
            )

        # If we exhausted the revisions without approval, say so clearly: the
        # last reviewer verdict (REVISIONS_NEEDED + feedback) is already on
        # screen, and the user can decide what to do next.
        if not approved:
            self.call_from_thread(
                self._log,
                f"[yellow]Reached the limit of {REVISION_LIMIT} revisions without approval.[/yellow]",
            )

        # The reviewer's final verdict is already on screen. Re-enable input.
        self.call_from_thread(self._enable_input)

    def _run_agent_turn(self, role: str, user_text: str) -> str:
        """Run ONE agent turn for a given role; return its final text answer.

        This is the extracted inner loop of the old run_turn, made generic:
        - uses the role's OWN conversation history (_role_messages[role]),
        - uses the role's OWN tool schemas + registry,
        - streams the answer live under the role's colored label,
        - handles ToolResult / EditProposal / ShellProposal exactly as before
          (the user confirmation modals are unchanged),
        - returns the final text (used for handoffs and markers).
        """
        role_cfg = AGENT_ROLES[role]
        msgs = self._role_messages[role]

        # Print the role's colored label so the user sees who is talking.
        # The "chat" role has label=None (original single-agent behavior), so
        # nothing is printed and it looks like the classic assistant answer.
        if role_cfg["label"]:
            self.call_from_thread(
                self._log,
                f"[bold {role_cfg['color']}]{role_cfg['label']}:[/bold {role_cfg['color']}]",
            )

        # Add the user's message (or handoff text) to the role's history.
        msgs.append({"role": "user", "content": user_text})

        # Safety valve: cap on tool-calling rounds per turn. Keep this LOW: with
        # reasoning effort enabled, every round streams a long chain-of-thought
        # before each tool call, so a large value here means the model can loop
        # almost forever reading files (the "blocking" you saw). 10 is a
        # reasonable middle ground; 5 is the original value.
        MAX_TOOL_ROUNDS = 100
        tool_round = 0
        final_text = ""

        while True:
            tool_round += 1
            if tool_round > MAX_TOOL_ROUNDS:
                self.call_from_thread(self._log, "[yellow]Maximum tool rounds reached.[/yellow]")
                break

            try:
                # _chat() streams the reply: the on_content/on_reasoning callbacks
                # receive the fragments as they arrive. Since we're in the worker
                # thread, every UI update goes through call_from_thread. It
                # returns (message, finish_reason): finish_reason tells us WHY
                # the stream ended (see _chat).
                message, finish_reason = _chat(
                    msgs,
                    ROLE_SCHEMAS[role],
                    on_content=lambda chunk: self.call_from_thread(self._log_stream, chunk),
                    on_reasoning=lambda chunk: self.call_from_thread(self._log_reasoning, chunk),
                )
            except httpx.HTTPError as error:
                self.call_from_thread(self._log, f"[red]API error: {error}[/red]")
                break

            # Move whatever was streamed (partial answer or chain-of-thought)
            # from the live buffer into the persistent log before continuing.
            self.call_from_thread(self._flush_stream)

            tool_calls = message.get("tool_calls") or []
            # Belt-and-suspenders: _chat() already strips reasoning_content,
            # but pop it here too so no future caller of _chat() can
            # reintroduce it into history.
            message.pop("reasoning_content", None)
            msgs.append(message)

            if not tool_calls:
                # If the stream was TRUNCATED by the max-token limit (typical
                # with reasoning=max: the chain-of-thought eats the whole output
                # budget and the visible answer never arrives), warn the user
                # instead of ending silently — that's the "text stops with
                # thinking mode" symptom.
                if finish_reason == "length":
                    self.call_from_thread(
                        self._log,
                        "[yellow]Response truncated: the model ran out of token budget "
                        "during reasoning. Try /variants with a lower reasoning effort.[/yellow]",
                    )
                # Capture the final text (used for handoffs and markers), then
                # end this role's turn.
                final_text = message.get("content") or ""
                break

            for tool_call in tool_calls:
                tool_call_id = tool_call["id"]
                tool_name = tool_call["function"]["name"]
                raw_arguments = tool_call["function"].get("arguments", "{}")

                # DeepSeek returns arguments as a JSON STRING: we parse them
                # ourselves.
                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError:
                    arguments = {}

                self.call_from_thread(self._log_tool, f"Calling tool: {tool_name} {arguments}")

                # Look up the real function by name (no eval: safer).
                function = ROLE_REGISTRY[role].get(tool_name)
                if function is None:
                    result = f"Unknown tool: {tool_name}"
                else:
                    # The model can hallucinate arguments that the tool does not
                    # accept (e.g. it assumes read_file has a start_line param).
                    # NEVER let that crash the worker: return the error as a
                    # normal tool result so the model sees it and can correct
                    # itself instead of killing the whole turn.
                    try:
                        result = function(**arguments)
                    except TypeError as exc:
                        result = f"Tool {tool_name} call failed: {exc}"

                # Structured results (ToolResult): details go only to the log;
                # the model gets only the text (content).
                if isinstance(result, ToolResult):
                    if result.details:
                        self.call_from_thread(self._log_tool, f"Tool details: {result.details}")
                    result = result.content

                # edit_file/copy_file do NOT write: they return an EditProposal.
                # Here we ask the user for confirmation via a modal. We pass the
                # tool name so the modal can badge the proposal EDIT vs COPY.
                if isinstance(result, EditProposal):
                    result = self._confirm_edit(result, tool_name)

                # run_shell does NOT execute: it returns a ShellProposal. Same
                # confirmation pattern: show the command, execute only on "y".
                if isinstance(result, ShellProposal):
                    result = self._confirm_shell(result)

                msgs.append({"role": "tool", "tool_call_id": tool_call_id, "content": str(result)})

                if tool_name == "load_skill":
                    msgs.append({"role": "system", "content": result})

        # Return the role's final answer text so the orchestrator can decide
        # (markers) and hand it off to the next role.
        return final_text

    def _confirm_edit(self, proposal: EditProposal, action: str):
        """Block the worker thread until the user answers the modal.

        THE PROBLEM: this code runs in the worker thread, but the modal must be
        shown on the event loop. The solution is a `threading.Event`:
        1. the thread asks the event loop to show the modal (call_from_thread);
        2. then it BLOCKS on event.wait();
        3. when the user presses a key, the modal calls on_answer, which puts the
           answer into the `holder` dict and releases the event;
        4. the thread resumes, reads the answer and decides whether to write the
           file.
        """
        event = threading.Event()
        holder = {}

        def on_answer(answer):
            # Runs on the event loop when the modal is dismissed.
            holder["answer"] = answer
            event.set()

        # Push the modal onto the event loop from the worker thread.
        self.call_from_thread(self._show_confirm, proposal, action, on_answer)

        # Block this worker thread until the modal is dismissed.
        event.wait()

        confirmed = holder.get("answer", False)
        if confirmed:
            # mkdir(parents=True, exist_ok=True) creates the parent folders if
            # missing; write_text writes the new file content.
            Path(proposal.path).parent.mkdir(parents=True, exist_ok=True)
            Path(proposal.path).write_text(proposal.new_content, encoding="utf-8")
            return "File modified."
        return "Edit cancelled by the user."

    def _show_confirm(self, proposal: EditProposal, action: str, on_answer) -> None:
        # push_screen shows the modal; `callback` receives the dismiss result
        # (True/False) and forwards it to on_answer, which releases the waiting
        # thread.
        self.push_screen(ConfirmModal(proposal, action, on_answer), callback=on_answer)

    def _confirm_shell(self, proposal: ShellProposal):
        """Block the worker thread until the user confirms the shell command.

        Same threading.Event pattern as _confirm_edit (see its docstring for the
        4-step explanation). The difference: on "y" we call execute_shell() from
        tools.py, which actually runs the command with a timeout and truncation.
        On "n" (the safe default) nothing runs.
        """
        event = threading.Event()
        holder = {}

        def on_answer(answer):
            # Runs on the event loop when the modal is dismissed.
            holder["answer"] = answer
            event.set()

        # Push the modal onto the event loop from the worker thread.
        self.call_from_thread(self._show_shell_confirm, proposal, on_answer)

        # Block this worker thread until the modal is dismissed.
        event.wait()

        confirmed = holder.get("answer", False)
        if confirmed:
            # The user said yes: now (and only now) execute the command.
            return execute_shell(proposal)
        return "Command cancelled by the user."

    def _show_shell_confirm(self, proposal: ShellProposal, on_answer) -> None:
        # push_screen shows the shell modal; `callback` forwards the dismiss
        # result to on_answer, which releases the waiting thread.
        self.push_screen(ShellModal(proposal, on_answer), callback=on_answer)

    def _enable_input(self) -> None:
        # Re-enables the input when the turn is done (runs on the event loop).
        # Force an immediate render so the final fragments (still pending in the
        # throttled buffer) are on screen before the user types again.
        self._force_render()
        self.query_one("#input", Input).disabled = False
        self.query_one("#input", Input).focus()


if __name__ == "__main__":
    AgentApp().run()
