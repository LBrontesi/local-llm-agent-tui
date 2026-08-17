"""Local Qwen coding agent with a plain terminal interface.

This is the application's central entrypoint. It uses input()/print() for the
conversation and contains the agent loop, streaming chat adapter, and diff
confirmation flow.

The model streams directly to stdout, and file/shell proposals are confirmed
with a plain [y/N] prompt before they take effect.

Features:
- streaming typewriter effect for the answer
- chain-of-thought printed dimmed when thinking is on (/think toggles it)
- tool-call logs shown in cyan
- colored diff + [y/N] confirmation for edit_file/copy_file
- exit/quit commands
"""

import json
import difflib
import os
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path

import httpx

from rich.markup import escape
from rich.console import Console

# Shared tools used by the agent.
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

# Ollama's `qwen3.5:9b` tag is the Q4_K_M quantization.
MODEL = "qwen3.5:9b"
NUM_CTX = 8192
THINKING_ENABLED = False
TIMEOUT_BY_THINKING = {False: 60, True: 300}
BASE_URL = "http://localhost:11434/api/chat"
DEBUG_ENABLED = os.environ.get("AGENT_DEBUG", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _trace_jsonable(value):
    """Convert trace values into JSON-friendly data without losing details."""
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, dict):
        return {str(key): _trace_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_trace_jsonable(item) for item in value]
    return value


def _format_trace_payload(value) -> str:
    """Pretty-print arbitrary trace data, including model-generated text."""
    return json.dumps(
        _trace_jsonable(value),
        ensure_ascii=False,
        indent=2,
        default=str,
    )


# Map Python type hints to JSON schema types. Ollama needs an explicit JSON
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
    """Build an Ollama tool schema from a plain Python function.

    Ollama expects an EXPLICIT JSON schema for every tool. Here we build that
    schema from the signature, docstring and type hints.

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
# - /think: toggles model thinking on or off.
# - /debug: toggles the full request/response trace.
# - /code:     toggles the 3-agent loop (planner/editor/reviewer) on/off.
# - /plan:     toggles plan mode (planner only, produces a plan and stops).
# - /exit:     quits the application.
# - /new:      starts a new session (resetting the conversation).
COMMANDS = [
    ("/think", "toggle thinking mode"),
    ("/debug", "toggle full model request/response trace"),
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
#               each still confirmed by the user at the terminal prompt).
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


def _ollama_messages(messages: list) -> list:
    """Copy messages with tool-call arguments in Ollama's required shape.

    The agent loop keeps arguments as JSON strings for its OpenAI-shaped
    internal history. This model's Ollama template requires those arguments to
    be decoded objects when the history is sent back to `/api/chat`.
    """
    normalized = []
    for message in messages:
        out_message = dict(message)
        if out_message.get("role") == "assistant" and out_message.get("tool_calls"):
            out_calls = []
            for call in out_message["tool_calls"]:
                out_call = dict(call)
                function = dict(out_call.get("function") or {})
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                if not isinstance(arguments, dict):
                    arguments = {}
                function["arguments"] = arguments
                out_call["function"] = function
                out_calls.append(out_call)
            out_message["tool_calls"] = out_calls
        normalized.append(out_message)
    return normalized


def _chat(
    messages: list,
    tools: list,
    on_content=None,
    on_reasoning=None,
    on_trace=None,
) -> dict:
    """Send the conversation to Ollama, stream the reply, and return it.

    ``on_trace`` receives the normalized request body with tool schemas hidden,
    a compact summary of the streamed NDJSON response, and the assembled
    response. It is deliberately isolated behind a callback so tracing is
    optional and cannot affect the agent loop.
    """
    def emit_trace(event: str, payload) -> None:
        if on_trace is None:
            return
        try:
            on_trace(event, payload)
        except Exception:
            # Observability must never break a model request.
            pass

    normalized_messages = _ollama_messages(messages)
    body = {
        "model": MODEL,
        "messages": normalized_messages,
        "tools": tools,
        "stream": True,
        "think": THINKING_ENABLED,
        "options": {"num_ctx": NUM_CTX},
    }
    # Send full schemas to Ollama, but keep the debug rendering compact.
    trace_body = dict(body)
    trace_body["tools"] = {
        "hidden": True,
        "count": len(tools),
        "names": [
            (schema.get("function") or {}).get("name", "<unnamed>")
            for schema in tools
        ],
    }

    emit_trace(
        "model_request",
        {
            "method": "POST",
            "url": BASE_URL,
            "headers": {"Content-Type": "application/json"},
            "timeout_seconds": TIMEOUT_BY_THINKING[THINKING_ENABLED],
            "body": trace_body,
        },
    )

    # Accumulators for streamed answer, tool-call fragments, and trace stats.
    content_parts = []
    thinking_parts = []
    tool_calls = {}
    finish_reason = ""
    response_chunk_count = 0
    response_bytes = 0
    parse_error_count = 0
    last_parse_error = None

    with httpx.stream(
        "POST",
        BASE_URL,
        headers={"Content-Type": "application/json"},
        json=body,
        timeout=TIMEOUT_BY_THINKING[THINKING_ENABLED],
    ) as response:
        headers = getattr(response, "headers", None)
        emit_trace(
            "http_response",
            {
                "status_code": getattr(response, "status_code", None),
                "headers": dict(headers) if headers is not None else {},
            },
        )
        response.raise_for_status()

        for line in response.iter_lines():
            raw_line = (
                line.decode("utf-8", errors="replace")
                if isinstance(line, bytes)
                else str(line)
            )
            if not raw_line.strip():
                continue
            response_chunk_count += 1
            response_bytes += len(raw_line.encode("utf-8"))
            try:
                chunk = json.loads(raw_line)
            except json.JSONDecodeError as error:
                parse_error_count += 1
                last_parse_error = {"raw_line": raw_line, "error": str(error)}
                continue

            msg = chunk.get("message") or {}
            if msg.get("content"):
                content_parts.append(msg["content"])
                if on_content:
                    on_content(msg["content"])

            if msg.get("thinking"):
                thinking_parts.append(msg["thinking"])
                if on_reasoning:
                    on_reasoning(msg["thinking"])

            # Ollama returns tool-call arguments as objects. Re-encode them so
            # the agent loop can keep its existing OpenAI-shaped history.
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

            if chunk.get("done"):
                finish_reason = chunk.get("done_reason") or "stop"

    # Keep thinking text for live display only. It must not be sent back in
    # history on the next turn.
    message = {
        "role": "assistant",
        "content": "".join(content_parts),
    }
    if tool_calls:
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]

    thinking_text = "".join(thinking_parts)
    stream_summary = {
        "chunk_count": response_chunk_count,
        "bytes": response_bytes,
        "parse_error_count": parse_error_count,
        "thinking_bytes": len(thinking_text.encode("utf-8")),
    }
    if last_parse_error is not None:
        stream_summary["last_parse_error"] = last_parse_error
    emit_trace("model_response_stream_summary", stream_summary)
    emit_trace(
        "model_response_complete",
        {
            "message": message,
            "thinking": thinking_text,
            "finish_reason": finish_reason,
        },
    )

    return message, finish_reason


# Matches a unified-diff hunk header like "@@ -12,6 +12,7 @@":
# the two numbers are the OLD-file line number and the NEW-file line number
# where this hunk starts. We track them as we walk the diff so every +/- line
# can be annotated with its real file line number.
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _render_diff(proposal: EditProposal) -> tuple[str, int, int]:
    """Render a proposal's unified diff as Rich-markup colored terminal text.

    Returns (colored_text, added_lines, removed_lines):
    - colored_text: the diff with each added/removed line prefixed by its
      file line number (e.g. " 12 +print(x)"), colored as before: cyan
      headers, green additions, red removals.
    - added/removed counts, shown below the terminal diff.

    Rich tags ([green], [red], [cyan]) provide the colors, and `escape()` keeps
    literal brackets in edited content from being parsed as markup.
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



MAX_TOOL_ROUNDS = 100


class TerminalAgent:
    """Run the agent loop using only standard terminal input and output."""

    def __init__(self) -> None:
        self.debug = DEBUG_ENABLED
        self.code_mode = False
        self.plan_mode = False
        self.last_plan = None
        self.messages = {
            role: [dict(ROLE_SYSTEM[role])]
            for role in AGENT_ROLES
        }

    def trace(self, role: str, event: str, payload, tool_round=None) -> None:
        if not self.debug:
            return
        round_text = f" round={tool_round}" if tool_round is not None else ""
        print(f"\n[debug] {event} role={role}{round_text}")
        print(_format_trace_payload(payload))

    def run_turn(self, user_text: str) -> None:
        if self.plan_mode:
            plan = self.run_agent_turn("planner", user_text)
            if MARKER_NO_CHANGES in plan:
                return
            self.last_plan = plan
            print("Plan ready. Turn on /code, then send a message to execute it.")
        elif self.code_mode:
            if self.last_plan is not None:
                plan = self.last_plan
                self.last_plan = None
            else:
                plan = self.run_agent_turn("planner", user_text)
                if MARKER_NO_CHANGES in plan:
                    return
            self.execute_plan(plan, user_text)
        else:
            self.run_agent_turn("chat", user_text)

    def execute_plan(self, plan: str, user_request: str | None) -> None:
        editor_input = _build_editor_input(plan, user_request)
        approved = False
        for revision in range(REVISION_LIMIT + 1):
            if revision:
                print(f"\n--- Revision {revision} ---")
            editor_out = self.run_agent_turn("editor", editor_input)
            verdict = self.run_agent_turn(
                "reviewer",
                f"Plan:\n{plan}\n\nEditor changes:\n{editor_out}",
            )
            if MARKER_APPROVED in verdict:
                approved = True
                break
            editor_input = (
                (f"User request:\n{user_request}\n\n" if user_request else "")
                + f"Plan:\n{plan}\n\n"
                + f"Editor changes:\n{editor_out}\n\n"
                + f"Reviewer feedback:\n{verdict}\n\n"
                + "Fix the issues above."
            )
        if not approved:
            print(f"Reached the limit of {REVISION_LIMIT} revisions without approval.")

    def run_agent_turn(self, role: str, user_text: str) -> str:
        role_config = AGENT_ROLES[role]
        messages = self.messages[role]
        self.trace(role, "agent_turn_started", {
            "input": user_text,
            "history_messages_before": len(messages),
        })
        if role_config["label"]:
            print(f"\n{role_config['label']}:")
        messages.append({"role": "user", "content": user_text})
        final_text = ""

        for tool_round in range(1, MAX_TOOL_ROUNDS + 1):
            thinking_started = False
            content_started = False

            def on_reasoning(chunk: str) -> None:
                nonlocal thinking_started
                if not thinking_started:
                    print("Thinking: ", end="", flush=True)
                    thinking_started = True
                print(chunk, end="", flush=True)

            def on_content(chunk: str) -> None:
                nonlocal content_started
                if thinking_started and not content_started:
                    print("\n\nAnswer: ", end="", flush=True)
                    content_started = True
                print(chunk, end="", flush=True)

            try:
                message, finish_reason = _chat(
                    messages,
                    ROLE_SCHEMAS[role],
                    on_content=on_content,
                    on_reasoning=on_reasoning,
                    on_trace=lambda event, payload: self.trace(
                        role, event, payload, tool_round
                    ),
                )
            except httpx.HTTPError as error:
                print(f"\nAPI error: {error}")
                self.trace(role, "model_request_error", {
                    "error_type": type(error).__name__,
                    "error": str(error),
                }, tool_round)
                break

            if thinking_started or content_started or message.get("content"):
                print()
            messages.append(message)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                final_text = message.get("content") or ""
                if finish_reason == "length":
                    print("Response truncated: token budget exhausted.")
                break

            for tool_call in tool_calls:
                tool_id = tool_call["id"]
                function_data = tool_call["function"]
                tool_name = function_data["name"]
                raw_arguments = function_data.get("arguments", "{}")
                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError:
                    arguments = {}
                print(f"\nTool: {tool_name} {arguments}")
                self.trace(role, "tool_call_received", {
                    "tool_call": tool_call,
                    "parsed_arguments": arguments,
                }, tool_round)
                function = ROLE_REGISTRY[role].get(tool_name)
                if function is None:
                    result = f"Unknown tool: {tool_name}"
                else:
                    try:
                        result = function(**arguments)
                    except TypeError as error:
                        result = f"Tool {tool_name} call failed: {error}"
                self.trace(role, "tool_returned", {
                    "tool_name": tool_name,
                    "result": _trace_jsonable(result),
                }, tool_round)
                if isinstance(result, ToolResult):
                    if result.details:
                        print(f"Tool details: {result.details}")
                    result = result.content
                if isinstance(result, EditProposal):
                    result = self.confirm_edit(result, tool_name)
                if isinstance(result, ShellProposal):
                    result = self.confirm_shell(result)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_id,
                    "content": str(result),
                })
                if tool_name == "load_skill":
                    messages.append({"role": "system", "content": result})
        else:
            print("Maximum tool rounds reached.")

        self.trace(role, "agent_turn_finished", {
            "final_text": final_text,
            "history_messages_after": len(messages),
        })
        return final_text

    def confirm_edit(self, proposal: EditProposal, action: str) -> str:
        diff, added, removed = _render_diff(proposal)
        Console().print(diff)
        print(f"{added} added, {removed} removed")
        if input("Apply change? [y/N] ").strip().lower() != "y":
            return "Edit cancelled by the user."
        Path(proposal.path).parent.mkdir(parents=True, exist_ok=True)
        Path(proposal.path).write_text(proposal.new_content, encoding="utf-8")
        return "File modified."

    def confirm_shell(self, proposal: ShellProposal) -> str:
        print(f"Command: {proposal.command}")
        if input("Run command? [y/N] ").strip().lower() != "y":
            return "Command cancelled by the user."
        return execute_shell(proposal)

    def toggle_debug(self, command: str) -> None:
        self.debug = not self.debug if command == "/debug" else command == "/debug on"
        print(f"Detailed model trace: {'ON' if self.debug else 'OFF'}")

    def reset(self) -> None:
        self.messages = {role: [dict(ROLE_SYSTEM[role])] for role in AGENT_ROLES}
        self.last_plan = None
        print("New session started.")


def main() -> None:
    agent = TerminalAgent()
    print(f"Qwen agent ready ({MODEL}). Type /exit to quit.")
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            break
        if user_text == "/think":
            THINKING_ENABLED = globals()["THINKING_ENABLED"]
            globals()["THINKING_ENABLED"] = not THINKING_ENABLED
            print(f"Thinking: {'ON' if globals()['THINKING_ENABLED'] else 'OFF'}")
        elif user_text in {"/debug", "/debug on", "/debug off"}:
            agent.toggle_debug(user_text)
        elif user_text == "/code":
            agent.code_mode = not agent.code_mode
            agent.plan_mode = False
            print(f"Code mode: {'ON' if agent.code_mode else 'OFF'}")
        elif user_text == "/plan":
            agent.plan_mode = not agent.plan_mode
            agent.code_mode = False
            print(f"Plan mode: {'ON' if agent.plan_mode else 'OFF'}")
        elif user_text == "/new":
            agent.reset()
        else:
            agent.run_turn(user_text)


if __name__ == "__main__":
    main()
