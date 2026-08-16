"""Shared fixtures for the test suite.

The most safety-critical part of the codebase is the file sandbox: edit_file
and copy_file must NEVER write outside the sandbox root. Tests therefore
repoint tools.EDIT_ROOT to a throwaway temp dir.

tools.EDIT_ROOT is computed at import time (from AGENT_EDIT_ROOT or the
default), so the `edit_root` fixture monkeypatches the module attribute
directly: this works regardless of import order and guarantees the real
./files is never touched.
"""

import tempfile
from pathlib import Path

import pytest

import tools


@pytest.fixture
def edit_root(monkeypatch):
    """Point tools.EDIT_ROOT at a fresh temp dir; yield its absolute Path.

    NB: .resolve() is REQUIRED here. On macOS tempfile.mkdtemp() returns a path
    like /var/folders/... where /var is a SYMLINK to /private/var: without
    resolving, tools.edit_file would compare its .resolve()d path
    (/private/var/...) against the unresolved root and reject every write with
    "Invalid path".
    """
    root = Path(tempfile.mkdtemp(prefix="agent-tests-")).resolve()
    monkeypatch.setattr(tools, "EDIT_ROOT", root)
    return root
