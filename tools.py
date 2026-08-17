"""Tools available to the local Qwen agent.

Each function here becomes a "tool" that the model can call. The harness
builds the tool definition from the function name, its docstring (as the
description) and its type hints (as the argument schema).

CONVENTIONS OF THIS FILE (for re-reading):
- Every function is "pure": no print(), no input(), no undeclared side
  effects. The result is returned as a string and sent to the model, which
  reasons about it.
- Errors are NOT raised with raise: a descriptive string is returned
  ("File not found: ..."). An exception would crash the agent loop; a string
  lets the model understand and try to correct itself.
- Every parameter has a type hint: that is what the harness uses to build the
  JSON schema of the tool's arguments.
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
# re: to compile the regex patterns the model passes to grep(). We compile
#   them ourselves (never eval) so a malformed pattern can be caught and
#   reported as a friendly error string instead of crashing the agent loop.
# fnmatch: glob-style name matching ("*.py") used by find_files(), with the
#   same case-sensitive semantics as pathlib's own glob implementation.
import re
import fnmatch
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
    (agent_qwen.py) that shows the command to the user and, ONLY after the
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


def read_file(
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Read a UTF-8 text file, optionally only a line range.

    start_line/end_line are 1-based and INCLUSIVE: read_file("a.py", 10, 20)
    returns lines 10..20. Omit both to read the whole file.

    Why ranges? Big files flood the model's context (see CONTEXT_WINDOW.md,
    proposal 2.8): with ranges the model can read a file in chunks and the
    harness caps what it can request at once.
    """
    file_path = Path(path)

    # Return friendly error strings instead of raising exceptions:
    # the model receives the returned string and can react to it (e.g. try a
    # different path). An exception would crash the whole agent loop.
    if not file_path.exists():
        return f"File not found: {path}"

    if not file_path.is_file():
        return f"Path is not a file: {path}"

    # Validate the requested range BEFORE reading (cheap, friendly errors).
    if start_line is not None and start_line < 1:
        return f"Invalid start_line {start_line}: line numbers are 1-based."
    if (
        start_line is not None
        and end_line is not None
        and end_line < start_line
    ):
        return f"Invalid range: end_line ({end_line}) < start_line ({start_line})."

    if start_line is None and end_line is None:
        # No range requested: plain whole-file read (most common case).
        return file_path.read_text(encoding="utf-8")

    lines = file_path.read_text(encoding="utf-8").splitlines(keepends=True)
    if start_line is not None and start_line > len(lines):
        return f"start_line {start_line} beyond file end ({len(lines)} lines)."
    if end_line is not None and end_line > len(lines):
        # Clamp instead of erroring: "read to the end" should just work even
        # if the model guessed the file length wrong.
        end_line = len(lines)

    start_idx = (start_line - 1) if start_line is not None else 0
    end_idx = end_line if end_line is not None else len(lines)
    return "".join(lines[start_idx:end_idx])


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

    # Anti-hallucination guard: if the model proposes typical placeholder
    # content ("file content here...") it almost certainly has NOT read the
    # real file and is making it up. Instead of proposing the edit, we tell it
    # explicitly. See _looks_like_placeholder for the full rationale.
    if file_path.exists():
        error = _looks_like_placeholder(new_content, old_content)
        if error:
            return error

    # All good: build the proposal WITHOUT writing.
    # The file will be written by agent.py only after the user's confirmation.
    # path=str(file_path): we pass the resolved absolute path, so agent.py
    # knows exactly where to write without recomputing it.
    return EditProposal(
        path=str(file_path),
        old_content=old_content,
        new_content=new_content,
    )


# --- write_file(): create a NEW file -----------------------------------------
#
# Why a dedicated tool when edit_file can already create files (old_content="")?
# Because for the MODEL the semantics matter: edit_file implies "modify what
# exists", write_file implies "put this content on disk". A dedicated tool lets
# the model express "create a new file" without having to reason about what the
# old content might be — and it lets US enforce a stricter rule: write_file
# REFUSES to touch existing files, so a model can never silently overwrite
# something it never read. To rewrite an existing file it must go through
# edit_file, which forces a read first (and its placeholder guard).

# Tokens that mark a text as "probably not real content". If the model proposes
# NEW content containing one of these, it almost certainly has NOT read the
# real file and is making the content up. Shared by edit_file and write_file.
_PLACEHOLDER_TOKENS = [
    "file content here",
    "your text here",
    "insert text here",
    "lorem ipsum",
    "placeholder",
    "esempio di contenuto",
]


def _looks_like_placeholder(new_content: str, old_content: str) -> str | None:
    """Return an error string if the proposed content looks placeholder-ish.

    The check only considers tokens the model has INTRODUCED, not the ones
    already present in the file: a file can legitimately contain a word of the
    list in its own source code (e.g. "esempio di contenuto" is in the list
    above) — without the comparison with old_content, every edit to that file
    would be rejected (false positive). A token already present before the edit
    cannot be a hallucination: the model read it there. For NEW files
    old_content is empty, so any token is considered introduced and the check
    stays complete.
    """
    lowered = new_content.lower()
    old_lowered = old_content.lower()
    if any(token in lowered and token not in old_lowered for token in _PLACEHOLDER_TOKENS):
        return (
            "The proposed content looks like a placeholder, not the real "
            "file content. You must first read the file with read_file, "
            "then pass its real content."
        )
    return None


def write_file(path: str, content: str) -> EditProposal | str:
    """Propose creating a NEW file inside the sandbox. Does NOT write anything.

    Returns an EditProposal (proposal not applied) or a string for error
    cases. The file must NOT exist yet: to modify an existing file use
    edit_file (and read it first with read_file). Like every write tool here,
    the actual writing happens in agent.py only after the user's "y".
    """
    # Same sandbox anchoring as edit_file: nest the model-supplied path inside
    # EDIT_ROOT, resolve it (so ".." is neutralized BEFORE the comparison) and
    # verify the result is still inside the root.
    file_path = (EDIT_ROOT / path).resolve()

    # Security check on the resolved path, identical to edit_file: the model
    # can pass "../" or an absolute path, but the final file must live inside
    # the sandbox or the proposal is refused without even asking the user.
    if not file_path.is_relative_to(EDIT_ROOT):
        return f"Invalid path: {path}"

    # The one rule that separates write_file from edit_file: the file must be
    # NEW. If it exists we refuse and point the model at the right tool — an
    # overwrite of unread content is exactly the mistake this tool exists to
    # prevent. (edit_file requires reading the current content first, so the
    # model cannot blindly destroy an existing file there either.)
    if file_path.exists():
        return (
            f"File already exists: {path}. Use edit_file to modify it "
            "(read it first with read_file, then pass the full new content)."
        )

    # Placeholder guard: for a NEW file any placeholder token is "introduced"
    # (there is no old content it could have read), so the check is complete.
    # This rejects stubs like "File content here..." the model sometimes emits
    # when it has not actually thought about what the file should contain.
    error = _looks_like_placeholder(content, "")
    if error:
        return error

    # Build the proposal WITHOUT writing: old_content="" tells agent.py to
    # show the full content as a "new file" diff in the terminal confirmation.
    # The file is written only after the user confirms with "y".
    return EditProposal(
        path=str(file_path),
        old_content="",
        new_content=content,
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



def list_files(
    path: str = ".",
    recursive: bool = False,
    max_results: int = 200,
) -> str:
    """List files and directories in a directory.

    Directories are marked with a trailing '/'; the listing is sorted
    alphabetically, with paths relative to the given directory. With
    recursive=True the whole subtree is listed (skipping .git/.venv/...);
    recursion and result count are capped by recursive/max_results. Returns
    "No files found in {path}." when the directory is empty.
    """
    dir_path = Path(path)

    # Return friendly error strings instead of raising exceptions:
    # the model receives the returned string and can react to it (e.g. try a
    # different path). An exception would crash the whole agent loop.
    if not dir_path.exists():
        return f"Directory not found: {path}"

    if not dir_path.is_dir():
        return f"Path is not a directory: {path}"

    entries = []      # relative paths; directories get a trailing '/'
    truncated = False # True once max_results is hit and we stop scanning

    if recursive:
        # dir_path.walk() (Python 3.12+) yields one (current_dir, dirnames,
        # filenames) triple per directory, top-down. We modify dirnames in
        # place to PRUNE the ignored subtrees (same as grep/find_files): .git,
        # .venv etc. are never even visited, so a big project stays fast.
        for current, dirnames, filenames in dir_path.walk():
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            for dirname in dirnames:
                entries.append(f"{str((current / dirname).relative_to(dir_path))}/")
                if len(entries) >= max_results:
                    truncated = True
                    break
            if truncated:
                break
            for filename in filenames:
                entries.append(str((current / filename).relative_to(dir_path)))
                if len(entries) >= max_results:
                    truncated = True
                    break
            if truncated:
                break
    else:
        # Non-recursive: only the top level. _SKIP_DIRS pruning is NOT applied
        # here (the ignored folders are themselves part of the listing).
        for item in dir_path.iterdir():
            entries.append(item.name + "/" if item.is_dir() else item.name)
            if len(entries) >= max_results:
                truncated = True
                break

    if not entries:
        return f"No files found in {path}."
    # Sort for a deterministic answer: the iterdir/walk order is filesystem-
    # dependent, exactly like find_files sorts its output.
    entries.sort()
    out = "\n".join(entries)
    if truncated:
        out += f"\n...(truncated at {max_results} results)"
    return out


# --- grep(): content search across project files -----------------------------
#
# read_file can only read ONE file at a time, and the model must already know
# WHICH file contains what it is looking for. grep is the answer to "I know a
# word/regex, but not the file": it walks the directory tree, scans every text
# file line by line and reports each match as "path:line: content".
#
# This is a big context saver: instead of reading whole files just to find one
# function definition, the model receives only the matching lines (see
# CONTEXT_WINDOW.md, proposal 2.8 — tool results must be capped).
#
# SAFETY NOTES:
# - It is a pure READ operation: like read_file/list_files it never writes, so
#   it is not limited to the EDIT_ROOT sandbox (the sandbox only gates writes).
# - Regexes are compiled with the `re` module: a broken pattern raises a
#   re.error, which we catch and turn into a friendly string (same convention
#   as the rest of the file: errors are returned, never raised).
# - Two caps protect the model's context: max_results stops the scan after N
#   matches, and each reported line is truncated to a fixed width.
# - Heavy folders (.git, .venv, node_modules, ...) are skipped: they would
#   flood the output with third-party matches and make every scan slow.

# Directory NAMES (not paths) that grep and find_files never descend into.
# They hold machine-generated code (virtualenvs, build caches, dependencies,
# VCS internals): searching them yields noise the model does not need and can
# easily be 100x bigger than the real project code.
_SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
}

# Max width of a single reported line (in characters). Longer lines are
# truncated: the match context is almost always near the start, and a 5000-char
# minified line would flood the context for no benefit.
_MAX_LINE_WIDTH = 200


def grep(
    pattern: str,
    path: str = ".",
    recursive: bool = True,
    case_sensitive: bool = True,
    max_results: int = 50,
) -> str:
    """Search files under a directory for a regex pattern; return matching lines.

    Returns one "relative/path:lineno: content" line per match. The pattern is
    a Python regex (plain text usually works as-is); set case_sensitive=False
    for case-insensitive matching. Recursion and result count are capped by
    recursive/max_results. Directories like .git or .venv are never searched.
    """
    # The directory to scan, relative to the working directory. ".".resolve()
    # is NOT applied here: we keep the path as given so the error messages
    # echo exactly what the model passed (a resolved absolute path is harder
    # for the model to relate back to its own input).
    dir_path = Path(path)

    # Friendly errors instead of exceptions (same convention as list_files):
    # the model receives the string and can correct the path.
    if not dir_path.exists():
        return f"Directory not found: {path}"
    if not dir_path.is_dir():
        return f"Path is not a directory: {path}"

    # Compile the regex ONCE, before scanning: re.compile fails fast with a
    # re.error if the pattern is malformed (e.g. an unclosed parenthesis the
    # model generated), and we report that instead of crashing the agent loop.
    # The IGNORECASE flag is only added when case_sensitive=False, so the
    # default behavior matches exactly what a developer's `grep` would do.
    try:
        flags = 0 if case_sensitive else re.IGNORECASE
        regex = re.compile(pattern, flags)
    except re.error as exc:
        return f"Invalid regex pattern: {pattern} ({exc})"

    results = []          # formatted "path:line: content" lines
    skipped_binary = 0    # count of non-UTF-8 files (binaries) skipped
    truncated = False     # True once max_results is hit and we stop scanning

    # dir_path.walk() (Python 3.12+) is the filesystem walker: it yields one
    # (current_dir, dirnames, filenames) triple per directory, top-down. Unlike
    # rglob it gives us the `dirnames` LIST, which we can modify in place to
    # PRUNE the walk: removing a name here means that subtree is never visited,
    # so .git/.venv/etc. are not just filtered but never even descended into —
    # on a big project that is the difference between scanning 200 files and
    # scanning 50.000.
    for current, dirnames, filenames in dir_path.walk():
        # Prune: delete every ignored directory name from dirnames BEFORE the
        # walker descends. The comparison is by NAME so any .git/.venv folder
        # at any depth is cut. Note we prune the CHILDREN, never the starting
        # directory itself: if the user explicitly asked to grep inside a
        # folder named "node_modules", that root is still searched — only its
        # own ignored subfolders are cut.
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        # Non-recursive mode: clear dirnames so the walker does not descend
        # below the starting directory at all.
        if not recursive:
            dirnames.clear()

        # filenames holds only the FILES directly inside `current`: no need to
        # check is_file() (the walker already classifies entries). Iterating
        # per file keeps memory flat even on huge trees.
        for filename in filenames:
            candidate = current / filename

            # Read as UTF-8. Binary files (images, compiled objects, archives)
            # raise UnicodeDecodeError: we skip them and count how many, so the
            # model knows why a match in, say, a PDF did not show up.
            try:
                content = candidate.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                skipped_binary += 1
                continue

            # Line-by-line match. splitlines() drops the newline characters, so
            # the reported content is already clean; enumerating from 1 gives
            # real file line numbers the model can use with
            # read_file(start_line=...).
            for lineno, line in enumerate(content.splitlines(), start=1):
                if not regex.search(line):
                    continue

                # Trim trailing whitespace and cut to _MAX_LINE_WIDTH. The
                # "..." suffix makes the truncation visible so the model knows
                # the full line is longer and can read_file that specific
                # range if needed.
                clipped = line.rstrip()
                if len(clipped) > _MAX_LINE_WIDTH:
                    clipped = clipped[:_MAX_LINE_WIDTH] + "..."
                results.append(f"{candidate.relative_to(dir_path)}:{lineno}: {clipped}")

                # Context cap: stop collecting as soon as the budget is spent.
                # We do NOT stop reading the current file mid-way (simpler, and
                # a single file rarely overflows the cap alone).
                if len(results) >= max_results:
                    truncated = True
                    break
            if truncated:
                # Abort the file loop too: no point reading more files once
                # the answer is complete.
                break
        if truncated:
            # And finally abort the walk itself: dir_path.walk() is a generator,
            # so breaking here really stops visiting directories.
            break

    # Assemble the answer. Note the walk order is filesystem-dependent (do not
    # rely on it); find_files sorts its output for determinism, grep does not
    # (sorting matches by path would mix line numbers from different files in
    # an order that does not reflect where the model should look first).
    if not results:
        return f"No matches for {pattern!r} in {dir_path}."
    out = "\n".join(results)
    # Tell the model the list was cut, so it can narrow the search (better
    # pattern, smaller directory) instead of assuming there are only 50
    # matches.
    if truncated:
        out += f"\n...(truncated at {max_results} results)"
    if skipped_binary:
        out += f"\n(skipped {skipped_binary} non-text files)"
    return out


# --- find_files(): locate files by glob pattern ------------------------------
#
# The counterpart of grep: grep finds CONTENT, find_files finds FILES by name.
# The model often knows the shape of a file ("tests/test_*.py",
# "**/*_view.py") but not where it lives; reading a whole directory listing
# and reasoning on it is wasteful and error-prone, so we let the filesystem do
# the matching with the standard glob syntax the model already knows.
#
# SAFETY NOTES: pure read, no sandbox restriction (like grep). The only guards
# are the same _SKIP_DIRS pruning and the max_results cap.

def find_files(
    pattern: str = "*",
    path: str = ".",
    recursive: bool = True,
    max_results: int = 50,
) -> str:
    """Find files under a directory whose name matches a glob pattern.

    The pattern uses standard glob syntax (e.g. "*.py", "test_*.py", "**/README*").
    Returns one relative path per line, sorted alphabetically. Directories like
    .git or .venv are never searched.
    """
    dir_path = Path(path)

    # Friendly errors instead of exceptions, same as every other tool here:
    # the model reads the string and can correct the path it passed.
    if not dir_path.exists():
        return f"Directory not found: {path}"
    if not dir_path.is_dir():
        return f"Path is not a directory: {path}"

    # A pattern containing "/" addresses whole SUBTREES ("tests/test_*.py",
    # "**/*_view.py"): pathlib.glob understands "/" and "**" natively, so we
    # delegate those to it. A plain name pattern ("*.py", "test_*") is matched
    # per-file with fnmatch inside our own pruned walk below.
    #
    # Why two paths? glob() alone cannot prune _SKIP_DIRS (it would scan all
    # of .venv too), while fnmatch alone does not understand "/" or "**".
    # Each pattern shape takes the route that handles it correctly.
    if "/" in pattern:
        matches = []   # relative paths, built by the loop below
        truncated = False
        for candidate in dir_path.glob(pattern):
            # Only regular FILES are reported; glob also yields directories
            # when the pattern matches one.
            if not candidate.is_file():
                continue
            # _SKIP_DIRS guard: glob cannot prune, so we filter the result
            # here. candidate.parts contains every path component, so a file
            # inside .venv is rejected even if the pattern explicitly named it.
            if any(part in _SKIP_DIRS for part in candidate.parts):
                continue
            matches.append(str(candidate.relative_to(dir_path)))
            # Context cap: stop collecting once the budget is spent.
            if len(matches) >= max_results:
                truncated = True
                break
    else:
        # Plain name pattern: our own walk, with the SAME pruning as grep
        # (dirnames is modified in place so ignored subtrees are never
        # visited). fnmatch.fnmatchcase matches the pattern against the bare
        # FILE NAME, exactly like pathlib's glob does internally (and it is
        # always case-sensitive, so results are deterministic on every OS).
        matches = []
        truncated = False
        for current, dirnames, filenames in dir_path.walk():
            # Prune ignored folders before descending (see grep for the full
            # rationale). The CHILDREN are pruned, never the root itself, so
            # an explicit search inside a folder named like a skip-dir still
            # works.
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            # Non-recursive mode: never descend below the starting directory.
            if not recursive:
                dirnames.clear()
            for filename in filenames:
                if not fnmatch.fnmatchcase(filename, pattern):
                    continue
                matches.append(str((current / filename).relative_to(dir_path)))
                # Context cap: stop the walk as soon as the budget is spent.
                if len(matches) >= max_results:
                    truncated = True
                    break
            if truncated:
                break

    if not matches:
        return f"No files found matching {pattern!r} in {dir_path}."
    # Sort for a deterministic answer: the model must never guess the order of
    # a directory walk (it differs between filesystems and runs).
    matches.sort()
    out = "\n".join(matches)
    if truncated:
        out += f"\n...(truncated at {max_results} results)"
    return out


# --- calculate(): general-purpose safe calculator ---------------------------
#
# The model often needs arithmetic beyond simple operations (percentages,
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
