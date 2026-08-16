"""Tests for the sandboxed file tools in tools.py.

These are the most safety-critical functions: path-traversal guards, the
no-op / anti-hallucination protection, and the human-confirmation
EditProposal flow.

The `edit_root` fixture (defined in conftest.py) repoints tools.EDIT_ROOT to
a throwaway temp dir, so the real ./files is never touched.
"""

from pathlib import Path

from tools import (
    EditProposal,
    read_file,
    list_files,
    edit_file,
    copy_file,
)


# --- read_file -------------------------------------------------------------

class TestReadFile:
    def test_reads_existing_file(self, edit_root):
        (edit_root / "a.txt").write_text("hello", encoding="utf-8")
        assert read_file(str(edit_root / "a.txt")) == "hello"

    def test_missing_file_returns_friendly_error(self, edit_root):
        result = read_file(str(edit_root / "nope.txt"))
        assert "File not found" in result

    def test_directory_path_is_rejected(self, edit_root):
        assert "Path is not a file" in read_file(str(edit_root))


# --- edit_file -------------------------------------------------------------

class TestEditFile:
    def test_returns_proposal_not_write(self, edit_root):
        proposal = edit_file("new.txt", "content")
        assert isinstance(proposal, EditProposal)
        # Nothing must have been written yet.
        assert not (edit_root / "new.txt").exists()

    def test_creates_new_file_specs(self, edit_root):
        proposal = edit_file("new.txt", "content")
        assert proposal.old_content == ""
        assert proposal.new_content == "content"
        assert proposal.path == str(edit_root / "new.txt")

    def test_proposal_path_is_inside_sandbox(self, edit_root):
        proposal = edit_file("sub/dir/a.txt", "x")
        resolved = Path(proposal.path)
        assert edit_root in resolved.parents

    def test_noop_when_content_unchanged(self, edit_root):
        (edit_root / "keepme.txt").write_text("same", encoding="utf-8")
        assert "No changes needed" in edit_file("keepme.txt", "same")

    def test_antihallucination_rejects_stub(self, edit_root):
        # The anti-hallucination guard rejects a bare stub body when the file
        # already contains real content. We build the stub string at runtime so
        # the token isn't a contiguous literal in this source file.
        stub = "insert text here"
        (edit_root / "real.txt").write_text("real content", encoding="utf-8")
        result = edit_file("real.txt", stub)
        assert "must first read the file" in result

    # --- path traversal guards ---
    def test_rejects_traversal_outside_sandbox(self):
        # ../ escapes the sandbox -> must be refused.
        assert "Invalid path" in edit_file("../escaped.txt", "attacker")

    def test_rejects_absolute_path_escaping(self, tmp_path):
        target = tmp_path / "outside.txt"
        target.write_text("secret", encoding="utf-8")
        assert "Invalid path" in edit_file(str(target), "hacked")


# --- copy_file -------------------------------------------------------------

class TestCopyFile:
    def test_returns_proposal_with_content(self, edit_root, tmp_path):
        source = tmp_path / "src.md"
        source.write_text("source bytes", encoding="utf-8")
        proposal = copy_file(str(source), "copy.md")
        assert isinstance(proposal, EditProposal)
        assert proposal.new_content == "source bytes"
        assert proposal.path == str(edit_root / "copy.md")
        # Not written until confirmed.
        assert not (edit_root / "copy.md").exists()

    def test_missing_source_is_friendly(self, tmp_path):
        result = copy_file(str(tmp_path / "missing.md"), "copy.md")
        assert "Source not found" in result
        assert "Working directory" in result

    def test_source_must_be_a_file(self, edit_root):
        assert "is not a file" in copy_file(str(edit_root), "copy.md")

    def test_rejects_escaping_destination(self, tmp_path):
        source = tmp_path / "src.md"
        source.write_text("x", encoding="utf-8")
        assert "Invalid destination" in copy_file(str(source), "../escape.md")


# --- list_files ------------------------------------------------------------

class TestListFiles:
    def test_lists_only_files(self, edit_root):
        (edit_root / "a.txt").write_text("", encoding="utf-8")
        (edit_root / "b.md").write_text("", encoding="utf-8")
        (edit_root / "sub").mkdir()
        names = list_files(str(edit_root))
        assert "a.txt" in names
        assert "b.md" in names
        # Directories are excluded.
        assert "sub" not in names

    def test_missing_dir_friendly(self):
        assert "Directory not found" in list_files("/nonexistent/dir/xyz")
