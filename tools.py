"""Tools available to the Qwen agent.

Each function here becomes a "tool" that the model can call. Ollama reads the
function name, its docstring (as the description) and its type hints (as the
argument schema) to build the tool definition it advertises to the model.

CONVENTIONS OF THIS FILE (for re-reading):
- Every function is "pure": no print(), no input(), no undeclared side
  effects. The result is returned as a string and sent to the model, which
  reasons about it.
- Errors are NOT raised with raise: a descriptive string is returned
  ("File not found: ..."). An exception would crash the agent loop; a string
  lets the model understand and try to correct itself.
- Every parameter has a type hint: that is what Ollama uses to build the JSON
  schema of the tool's arguments.
- The docstring is the description the model reads to decide WHEN to use the
  tool: it must be written with whoever reads it (the model) in mind.
"""

# datetime: for the current time (get_current_time).
# Path: for working with file paths cross-platform and safely.
# dataclass: to define EditProposal without hand-writing __init__/__repr__.
# difflib: to compute the diff between contents (used by agent.py to show
#   the change before confirmation).
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
import difflib
# ast: to validate the calculate() expression before evaluating it (never
# direct eval on model input). math: whitelisted math functions and constants
# (sqrt, sin, pi, e, ...).
import ast
import math
# subprocess: to run the shell commands proposed by the model (run_shell).
# NOTE: the command is NOT executed right away — run_shell only returns a
# ShellProposal; the actual execution happens in the harness AFTER confirmation.
import subprocess


# "Sandbox" folder: the only place where edit_file can write.
# .resolve() turns it into an ABSOLUTE path, so the is_relative_to comparison
# works even if the program is launched from another directory.
#
# The sandbox IS THE WORKING DIRECTORY (Path.cwd()), not the script folder:
# this works like Pi/opencode — do `cd /project` and launch the agent, and the
# model works on that project. Writing still always stays behind the user's
# [y/N] confirmation: EDIT_ROOT only defines the boundary.
# The AGENT_EDIT_ROOT environment variable allows moving the sandbox elsewhere
# (the test suite uses it to isolate writes in a temporary folder).
import os as _os

EDIT_ROOT = Path(
    _os.environ.get("AGENT_EDIT_ROOT") or Path.cwd()
).resolve()

@dataclass
class ShellProposal:
    """Description of a proposed shell command, without having run it yet.

    Same pattern as EditProposal: `run_shell` does NOT execute anything, it
    only returns these two pieces of data. It is the harness
    (agent_ds_tui.py) that shows the command to the user and, ONLY after the
    "y" confirmation, calls `execute_shell`.
    """

    command: str   # the exact command to run
    timeout: int   # timeout in seconds for the execution


def run_shell(command: str, timeout: int = 30) -> ShellProposal | str:
    """Propose a shell command to run. Does NOT execute anything.

    Returns a ShellProposal (command not executed); the actual execution
    happens in the harness only after the user confirms. Returns an error
    string only if the command is empty.
    """
    if not command or not command.strip():
        return "Empty command."
    return ShellProposal(command=command.strip(), timeout=timeout)


def execute_shell(proposal: ShellProposal) -> str:
    """Run the command of a ShellProposal already CONFIRMED by the user.

    This is the only function that actually executes: it is called by the
    harness AFTER confirmation, never directly by the model.
    - shell=True: the model writes natural commands ("pytest -q", "ls -la").
    - timeout: prevents a hanging command from blocking the agent forever.
    - The output is truncated to the last 4000 characters so as not to flood
      the model's context.
    """
    try:
        result = subprocess.run(
            proposal.command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=proposal.timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Command timed out after {proposal.timeout}s: {proposal.command}"

    # stdout + stderr merged: the model sees everything (errors included) and
    # can react to a failed command instead of crashing.
    out = (result.stdout or "") + (result.stderr or "")
    if len(out) > 4000:
        out = "...(truncated)...\n" + out[-4000:]

    prefix = f"exit code: {result.returncode}"
    return f"{prefix}\n{out}" if out else prefix


@dataclass
class EditProposal:
    """Description of a proposed edit, without having applied it yet.

    The tool does NOT write the file: it only returns these three pieces of
    data. agent.py uses them to show the diff and ask the user for
    confirmation, and only after the confirmation does it actually write.
    """

    # What @dataclass does: it automatically generates __init__, __repr__,
    # __eq__ and friends for the class, starting from the type annotations
    # below. Without the decorator I would have to write everything by hand.
    #
    # Why a dataclass and not a dict? With EditProposal(...) the fields are
    # named and mandatory: the code reading the proposal cannot mistype a key
    # (dict["contetn"] would be a silent error). Moreover, the class
    # "documents" on its own what information a proposal needs.
    #
    # Why does the tool return it? The edit_file signature says "EditProposal | str":
    # the tool signals "there is an edit to confirm" by returning an object of
    # this type, instead of writing directly. agent.py does
    # isinstance(result, EditProposal) to notice it and stop to ask for
    # confirmation. A plain string, instead, means error or "no changes".

    path: str         # absolute path (already resolved and verified inside the sandbox)
    old_content: str  # current file content, to compute the diff
    new_content: str  # content the file will have if the user confirms

    # Why is old_content inside the proposal and not re-read in agent.py?
    # Because between reading and confirming the file could change on disk;
    # by saving the old content here the diff always compares the same two
    # texts, and the confirmation concerns exactly the change shown.
    #
    # Why is old_content always a str, even if the file does not exist?
    # In that case it is "" (empty string): difflib works anyway and a
    # proposal with old="" means "create a new file".


def read_file(path: str) -> str:
    """Read the content of a UTF-8 text file."""
    file_path = Path(path)

    # Return friendly error strings instead of raising exceptions:
    # the model receives the returned string and can react to it (e.g. try a
    # different path). An exception would crash the whole agent loop.
    if not file_path.exists():
        return f"File not found: {path}"

    if not file_path.is_file():
        return f"Path is not a file: {path}"

    return file_path.read_text(encoding="utf-8")


def edit_file(path: str, new_content: str) -> EditProposal | str:
    """Propose an edit to a file inside the sandbox. Does NOT write anything.

    Returns an EditProposal (proposal not applied) or a string for error
    cases or when there is nothing to change.

    GOLDEN RULE: this function NEVER writes. Writing happens in agent.py,
    ONLY after the user has confirmed with "y". The reason: if the model
    could write directly, one of its mistakes would modify files with no
    possibility of human intervention.
    """
    # The path comes from the model, so it can contain ".." or be absolute.
    # We "nest" it inside EDIT_ROOT and then resolve it: so every ".." is
    # resolved BEFORE the comparison (a ".." cannot climb out of the root).
    #
    # EDIT_ROOT / path: concatenates the sandbox with the file name. If the
    # model passes "note.txt" we get "files/note.txt"; if it passes
    # "/etc/passwd", the absolute Path "wins" and replaces the root — but the
    # check below blocks it anyway.
    file_path = (EDIT_ROOT / path).resolve()

    # Security check: the final path must stay INSIDE the sandbox.
    # If the model passes "../notes.txt", after resolve it becomes something
    # outside EDIT_ROOT and is rejected here, before even asking for
    # confirmation.
    #
    # NB: the check happens ON THE RESOLVED PATH, not on the raw string.
    # "files/../notes.txt" as a string would start with "files/", but resolved
    # it becomes "notes.txt" (outside) and is rightly rejected.
    if not file_path.is_relative_to(EDIT_ROOT):
        return f"Invalid path: {path}"

    # Read the current content. If the file does not exist, "old" is an empty
    # string: so the same tool also serves to CREATE new files (just confirm).
    # Reading with encoding="utf-8" avoids problems with accented characters.
    if file_path.exists():
        old_content = file_path.read_text(encoding="utf-8")
    else:
        old_content = ""

    # No-op: if the model proposes content already identical to the current
    # one, there is no point in showing a diff and asking for confirmation, so
    # we answer right away. This also avoids creating empty files needlessly.
    if new_content == old_content:
        return "No changes needed."

    # Anti-hallucination guard: if the file already exists (has real content)
    # but the model proposes a typical placeholder content (e.g. "File content
    # here..."), it almost certainly has NOT read the file and is making it
    # up. Instead of proposing the edit, we tell it explicitly.
    if file_path.exists():
        placeholder_tokens = [
            "file content here",
            "your text here",
            "insert text here",
            "lorem ipsum",
            "placeholder",
            "esempio di contenuto",
        ]
        # We only check the tokens the model has INTRODUCED, not the ones
        # already present in the file: a file can legitimately contain a word
        # of the list in its own source code (e.g. "esempio di contenuto" is in
        # the list below) — without the comparison with old_content, every edit
        # to that file would be rejected (false positive). A token already
        # present before the edit cannot be a hallucination: the model read it
        # there. For NEW files old_content is empty, so any token is considered
        # introduced and the check stays complete.
        lowered = new_content.lower()
        old_lowered = old_content.lower()
        if any(token in lowered and token not in old_lowered for token in placeholder_tokens):
            return (
                "The proposed content looks like a placeholder, not the real "
                "file content. You must first read the file with read_file, "
                "then pass its real content as new_content."
            )

    # All good: build the proposal WITHOUT writing.
    # The file will be written by agent.py only after the user's confirmation.
    # path=str(file_path): we pass the resolved absolute path, so agent.py
    # knows exactly where to write without recomputing it.
    return EditProposal(
        path=str(file_path),
        old_content=old_content,
        new_content=new_content,
    )


def copy_file(source: str, destination: str) -> EditProposal | str:
    """Copy an existing file from ANYWHERE into the sandbox.

    It serves to bring a file that lives elsewhere into the sandbox (./files),
    e.g. a file on the Desktop. Like edit_file, it does NOT write right away:
    it builds a proposal (empty old_content = "create a new file") that
    agent.py will submit to the user's confirmation. The content is copied
    byte-by-byte from disk, so it is NOT regenerated by the model (no risk of
    altering the content during the copy).
    """
    # Source: any path on the computer. It is a READ, like read_file, so the
    # sandbox does not limit it. .resolve() normalizes any "..".
    source_path = Path(source).resolve()

    # Friendly errors instead of exceptions: the model receives a string and
    # can react (e.g. try another path) instead of crashing the agent.
    if not source_path.exists():
        # Informative message for the MODEL: saying "not found" is not enough,
        # because the model does not know which path to use. We show it the
        # resolved path and the working directory, so it can correct itself
        # (e.g. using the right absolute path instead of a wrong relative one).
        return (
            f"Source not found: {source} (resolved to {source_path}). "
            f"Working directory is {Path.cwd()}. "
            "Use the full absolute path to the file, e.g. /Users/<user>/Desktop/file.md."
        )

    if not source_path.is_file():
        return f"Source is not a file: {source}"

    # Destination: like in edit_file, we nest it inside EDIT_ROOT and resolve
    # it BEFORE the comparison, so the ".." cannot escape the sandbox. The
    # model must pass a relative name (e.g. "prova.md"), not an absolute path:
    # those get resolved and then rejected.
    dest_path = (EDIT_ROOT / destination).resolve()

    # Security check on the destination: it must stay INSIDE the sandbox.
    # If the model passes "../note.txt" as destination, after resolve it exits
    # EDIT_ROOT and is rejected before even asking for confirmation.
    if not dest_path.is_relative_to(EDIT_ROOT):
        return f"Invalid destination: {destination}"

    # Read the source file's content from disk.
    # Reading with encoding="utf-8" handles accented characters (e.g. "á",
    # "è") present in the file correctly.
    new_content = source_path.read_text(encoding="utf-8")

    # No-op: if a file with the same content already exists in the sandbox,
    # there is no point in proposing a copy. old_content=dest_path.read_text()
    # reads the destination file ONLY if it already exists.
    if dest_path.exists() and dest_path.read_text(encoding="utf-8") == new_content:
        return "File already up to date."

    # Build the copy proposal: old_content="" means agent.py will show the
    # full content as "new file to create". The actual writing happens in
    # agent.py, only after the user confirms with "y".
    return EditProposal(
        path=str(dest_path),
        old_content="",
        new_content=new_content,
    )



def list_files(path: str) -> str:
    """List all files in a directory."""
    dir_path = Path(path)

    # Return friendly error strings instead of raising exceptions:
    # the model receives the returned string and can react to it (e.g. try a
    # different path). An exception would crash the whole agent loop.
    if not dir_path.exists():
        return f"Directory not found: {path}"

    if not dir_path.is_dir():
        return f"Path is not a directory: {path}"

    # iterart() lists ALL items (files and folders); we filter with
    # `if f.is_file()` to keep only the files. The result is a list of Path
    # objects: we extract the names with f.name.
    files = [f for f in dir_path.iterdir() if f.is_file()]
    # "\n".join(...) joins the names with a newline: so the model receives a
    # readable list, one line per file.
    return "\n".join([f.name for f in files])   



def calculate_total(price: float, quantity: int) -> float:
    """Calculate the total price."""
    # Simple multiplication; the model calls this instead of doing math in
    # its own text output (LLMs are unreliable at arithmetic).
    return price * quantity


# --- calculate(): general-purpose safe calculator ---------------------------
#
# The model often needs arithmetic beyond calculate_total (percentages,
# averages, conversions...). LLMs are unreliable at math, so instead of doing
# the computation in its own text output the model calls this tool.
#
# SECURITY: the expression is NEVER evaluated with bare eval(). We parse it
# with the `ast` module, walk the tree and accept ONLY a strict whitelist of
# node types (numbers, arithmetic operators, unary +/-, parentheses, calls to
# whitelisted math functions, the pi/e constants). Everything else — attribute
# access, __import__, lambdas, comprehensions — is rejected with a friendly
# error string. Only after validation is the tree compiled and evaluated with
# an empty __builtins__ and the whitelist as the only globals.

# Callables usable inside calculate() expressions (name -> function).
_MATH_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
}

# Constants usable as bare names (functions above need parentheses).
_MATH_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def _validate_math_expression(node) -> str | None:
    """Check an AST node against the arithmetic whitelist.

    Returns None if the node is safe, otherwise a short error message.
    """
    if isinstance(node, ast.Expression):
        return _validate_math_expression(node.body)
    if isinstance(node, ast.Constant):
        # Only plain numbers are allowed; bool is an int subclass, so exclude
        # it explicitly (True/False are not useful in arithmetic here).
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return None
        return "only numeric constants are allowed"
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
            left_error = _validate_math_expression(node.left)
            if left_error:
                return left_error
            return _validate_math_expression(node.right)
        return "unsupported operator"
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, (ast.UAdd, ast.USub)):
            return _validate_math_expression(node.operand)
        return "unsupported operator"
    if isinstance(node, ast.Name):
        if node.id in _MATH_CONSTANTS:
            return None
        return f"unknown name '{node.id}'"
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            return "only whitelisted math functions can be called"
        if node.func.id not in _MATH_FUNCTIONS:
            return f"unknown function '{node.func.id}'"
        if node.keywords:
            return "keyword arguments are not allowed"
        for arg in node.args:
            arg_error = _validate_math_expression(arg)
            if arg_error:
                return arg_error
        return None
    # Everything else (attributes, subscripts, lambdas, comprehensions,
    # strings, ...) is rejected.
    return "unsupported syntax"


def calculate(expression: str) -> str:
    """Calculate a mathematical expression safely.

    Supports numbers, the operators + - * / // % **, parentheses, unary +/-
    and the whitelisted functions/constants sqrt, sin, cos, tan, log, log10,
    exp, abs, floor, ceil, pi, e. Arbitrary Python code is rejected with an
    error string (never raised), like every other tool in this file.
    """
    # Parse as a single expression: "2 +" or "x = 5" raise SyntaxError here,
    # before any evaluation happens.
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        return f"Invalid expression: {expression}"

    # Whitelist check on the AST: rejects attribute access, unknown names,
    # __import__, lambdas, comprehensions, etc.
    error = _validate_math_expression(tree)
    if error is not None:
        return f"Invalid expression: {error}"

    # Evaluate with EMPTY builtins and only the whitelist as globals. The
    # expression is already validated, but this belt-and-suspenders keeps
    # __builtins__ out of reach even if a validation bug slips through.
    try:
        result = eval(
            compile(tree, "<calculate>", "eval"),
            {"__builtins__": {}},
            {**_MATH_FUNCTIONS, **_MATH_CONSTANTS},
        )
    except Exception as exc:
        # ZeroDivisionError, OverflowError, ValueError from math functions...
        # Same convention as the rest of the file: return a string, never raise.
        return f"Invalid expression: {type(exc).__name__}: {exc}"

    # int results come back without ".0" (e.g. "2 + 2" -> "4", not "4.0");
    # sqrt(16) is 4.0 internally but reads better as "4".
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


def get_current_time() -> str:
    """Return the current local time."""
    # Formatted as HH:MM:SS (24-hour) from the machine's local timezone.
    # datetime.now() takes the local time; strftime formats the string.
    return datetime.now().strftime("%H:%M:%S")


def save_note(note: str) -> str:
    """Save a note locally."""
    # Open in append mode ("a") so existing notes are preserved and each new
    # note is written on its own line in notes.txt.
    #
    # NB: note the difference from edit_file — here we write IMMEDIATELY,
    # without confirmation. It is a deliberate choice: saving a note is a
    # low-risk operation, editing a file can be destructive.
    #
    # The note is saved in EDIT_ROOT (the project root), NOT in the CWD:
    # so it works identically from whichever directory the agent is launched
    # from (same anchoring as edit_file/copy_file).
    notes_path = EDIT_ROOT / "notes.txt"
    with open(notes_path, "a", encoding="utf-8") as file:
        file.write(note + "\n")
    return "Note saved successfully."


def read_notes() -> str:
    """Read saved notes."""
    notes_path = EDIT_ROOT / "notes.txt"
    try:
        with open(notes_path, "r", encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        # First run before any note has been saved: return a friendly message
        # instead of crashing.
        return "There are no saved notes."


def load_skill(name: str) -> str:
    """Load a skill by name."""
    # Skills live as Markdown files in the ./skills folder (anchored to
    # EDIT_ROOT, like notes.txt), named name.md. .resolve() makes both paths
    # absolute so the prefix check below works.
    #
    # Fallback: if the skill does not exist in the workspace
    # (EDIT_ROOT/skills), we also look in the script's built-in folder
    # (skills/), so the default skills (e.g. code-analysis) work even when
    # working on an external project that has no skills folder of its own.
    skills_dir = (EDIT_ROOT / "skills").resolve()
    skill_path = (skills_dir / f"{name}.md").resolve()

    if not skill_path.exists():
        bundled_dir = (Path(__file__).resolve().parent / "skills").resolve()
        bundled_path = (bundled_dir / f"{name}.md").resolve()
        if bundled_path.is_relative_to(bundled_dir) and bundled_path.exists():
            skills_dir = bundled_dir
            skill_path = bundled_path

    # Path traversal guard: ensure the resolved path is still INSIDE the
    # skills directory. This stops a malicious value like "../etc/passwd"
    # from reading arbitrary files on disk.
    #
    # Same pattern as edit_file: the model could pass a name with ".." to read
    # files outside the skills folder. The check on the resolved path prevents
    # it.
    if not skill_path.is_relative_to(skills_dir):
        return f"Invalid skill name: {name}"

    if not skill_path.exists():
        return f"Skill not found: {name}"

    # Return the raw Markdown content; agent.py injects it as a system message
    # so the model follows the skill's instructions.
    return skill_path.read_text(encoding="utf-8")
