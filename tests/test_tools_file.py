"""Tests for the sandboxed file tools in tools.py.

These are the most safety-critical functions: path-traversal guards, the
no-op / anti-hallucination protection, and the human-confirmation
EditProposal flow.

The `edit_root` fixture (defined in conftest.py) repoints tools.EDIT_ROOT to
a throwaway temp dir, so the real ./files is never touched.
"""

from pathlib import Path

import pytest

from tools import (
    EditProposal,
    read_file,
    list_files,
    grep,
    find_files,
    edit_file,
    write_file,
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

    # --- line ranges (the model's chunked-read capability) ---

    @pytest.fixture
    def five_lines(self, edit_root):
        p = edit_root / "five.txt"
        p.write_text("one\ntwo\nthree\nfour\nfive\n", encoding="utf-8")
        return p

    def test_range_returns_only_requested_lines(self, five_lines):
        result = read_file(str(five_lines), 2, 4)
        assert result == "two\nthree\nfour\n"

    def test_single_line_range(self, five_lines):
        assert read_file(str(five_lines), 3, 3) == "three\n"

    def test_start_without_end_reads_to_eof(self, five_lines):
        assert read_file(str(five_lines), 4) == "four\nfive\n"

    def test_end_past_eof_is_clamped(self, five_lines):
        assert read_file(str(five_lines), 4, 999) == "four\nfive\n"

    def test_start_past_eof_is_friendly(self, five_lines):
        assert "beyond file end" in read_file(str(five_lines), 99)

    def test_zero_based_start_is_friendly(self, five_lines):
        assert "1-based" in read_file(str(five_lines), 0)

    def test_inverted_range_is_friendly(self, five_lines):
        assert "Invalid range" in read_file(str(five_lines), 5, 2)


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


# --- write_file ------------------------------------------------------------

class TestWriteFile:
    def test_returns_proposal_not_write(self, edit_root):
        proposal = write_file("fresh.txt", "content")
        assert isinstance(proposal, EditProposal)
        # Nothing must have been written yet.
        assert not (edit_root / "fresh.txt").exists()

    def test_new_file_specs(self, edit_root):
        proposal = write_file("sub/fresh.txt", "hello")
        assert proposal.old_content == ""
        assert proposal.new_content == "hello"
        assert proposal.path == str(edit_root / "sub" / "fresh.txt")

    def test_refuses_existing_file(self, edit_root):
        (edit_root / "keep.txt").write_text("original", encoding="utf-8")
        result = write_file("keep.txt", "overwrite")
        assert "File already exists" in result
        assert "edit_file" in result
        # The original content must be untouched.
        assert (edit_root / "keep.txt").read_text(encoding="utf-8") == "original"

    def test_rejects_traversal_outside_sandbox(self):
        assert "Invalid path" in write_file("../escaped.txt", "attacker")

    def test_rejects_placeholder_content(self, edit_root):
        stub = "insert text here"
        result = write_file("new.txt", stub)
        assert "looks like a placeholder" in result
        assert not (edit_root / "new.txt").exists()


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
    def test_lists_files_and_directories(self, edit_root):
        (edit_root / "a.txt").write_text("", encoding="utf-8")
        (edit_root / "b.md").write_text("", encoding="utf-8")
        (edit_root / "sub").mkdir()
        names = list_files(str(edit_root))
        assert "a.txt" in names
        assert "b.md" in names
        # Directories are listed too, marked with a trailing '/'.
        assert "sub/" in names

    def test_recursive_lists_subtree(self, edit_root):
        (edit_root / "a.txt").write_text("", encoding="utf-8")
        (edit_root / "sub").mkdir()
        (edit_root / "sub" / "b.txt").write_text("", encoding="utf-8")
        # Default: top level only — the nested file stays hidden.
        names = list_files(str(edit_root))
        assert "sub/" in names
        assert "sub/b.txt" not in names
        # Recursive: the whole subtree appears.
        names = list_files(str(edit_root), recursive=True)
        assert "sub/" in names
        assert "sub/b.txt" in names

    def test_recursive_skips_ignored_directories(self, edit_root):
        (edit_root / "a.txt").write_text("", encoding="utf-8")
        (edit_root / ".venv").mkdir()
        (edit_root / ".venv" / "b.txt").write_text("", encoding="utf-8")
        result = list_files(str(edit_root), recursive=True)
        assert "a.txt" in result
        assert ".venv" not in result

    def test_results_are_capped(self, edit_root):
        for i in range(5):
            (edit_root / f"f{i}.txt").write_text("", encoding="utf-8")
        result = list_files(str(edit_root), max_results=2)
        assert "truncated at 2" in result

    def test_empty_directory_message(self, edit_root):
        assert "No files found" in list_files(str(edit_root))

    def test_missing_dir_friendly(self):
        assert "Directory not found" in list_files("/nonexistent/dir/xyz")


# --- grep ------------------------------------------------------------------

class TestGrep:
    @pytest.fixture
    def tree(self, edit_root):
        (edit_root / "a.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
        (edit_root / "sub").mkdir()
        (edit_root / "sub" / "b.py").write_text("print('hello')\n", encoding="utf-8")
        return edit_root

    def test_finds_matches_with_file_and_line(self, tree):
        result = grep("hello", str(tree))
        assert "a.py:1: def hello():" in result
        assert "sub/b.py:1: print('hello')" in result

    def test_case_insensitive_flag(self, edit_root):
        (edit_root / "a.txt").write_text("HELLO\n", encoding="utf-8")
        assert "No matches" in grep("hello", str(edit_root))
        assert "a.txt:1: HELLO" in grep("hello", str(edit_root), case_sensitive=False)

    def test_invalid_regex_is_friendly(self, edit_root):
        assert "Invalid regex pattern" in grep("([", str(edit_root))

    def test_missing_dir_friendly(self):
        assert "Directory not found" in grep("x", "/nonexistent/dir/xyz")

    def test_no_matches_message(self, edit_root):
        (edit_root / "a.txt").write_text("nothing here", encoding="utf-8")
        assert "No matches" in grep("needle", str(edit_root))

    def test_skips_ignored_directories(self, edit_root):
        (edit_root / "a.txt").write_text("needle", encoding="utf-8")
        (edit_root / ".git").mkdir()
        (edit_root / ".git" / "b.txt").write_text("needle", encoding="utf-8")
        (edit_root / ".venv").mkdir()
        (edit_root / ".venv" / "c.txt").write_text("needle", encoding="utf-8")
        result = grep("needle", str(edit_root))
        assert "a.txt:1: needle" in result
        assert ".git" not in result
        assert ".venv" not in result

    def test_non_recursive_stays_in_root(self, tree):
        result = grep("hello", str(tree), recursive=False)
        assert "a.py:1" in result
        assert "sub/b.py" not in result

    def test_results_are_capped(self, edit_root):
        for i in range(5):
            (edit_root / f"f{i}.txt").write_text(f"needle{i}\n", encoding="utf-8")
        result = grep("needle", str(edit_root), max_results=2)
        assert "truncated at 2" in result
        # Exactly 2 match lines plus the truncation note; the walk order is
        # filesystem-dependent, so we count lines instead of naming files.
        assert len(result.splitlines()) == 3

    def test_skips_binary_files(self, edit_root):
        (edit_root / "a.txt").write_text("needle\n", encoding="utf-8")
        (edit_root / "img.bin").write_bytes(b"\xff\xfe\x00needle")
        result = grep("needle", str(edit_root))
        assert "a.txt:1: needle" in result
        assert "skipped 1 non-text files" in result


# --- find_files ------------------------------------------------------------

class TestFindFiles:
    @pytest.fixture
    def tree(self, edit_root):
        (edit_root / "a.py").write_text("", encoding="utf-8")
        (edit_root / "b.txt").write_text("", encoding="utf-8")
        (edit_root / "sub").mkdir()
        (edit_root / "sub" / "c.py").write_text("", encoding="utf-8")
        return edit_root

    def test_matches_glob_pattern(self, tree):
        result = find_files("*.py", str(tree))
        assert "a.py" in result
        assert "sub/c.py" in result
        assert "b.txt" not in result

    def test_non_recursive_stays_in_root(self, tree):
        assert "sub/c.py" not in find_files("*.py", str(tree), recursive=False)

    def test_pathful_pattern(self, edit_root):
        (edit_root / "tests").mkdir()
        (edit_root / "tests" / "test_a.py").write_text("", encoding="utf-8")
        (edit_root / "test_b.py").write_text("", encoding="utf-8")
        result = find_files("tests/test_*.py", str(edit_root))
        assert "tests/test_a.py" in result
        assert "test_b.py" not in result

    def test_skips_ignored_directories(self, edit_root):
        (edit_root / "a.txt").write_text("", encoding="utf-8")
        (edit_root / ".venv").mkdir()
        (edit_root / ".venv" / "b.txt").write_text("", encoding="utf-8")
        assert ".venv" not in find_files("*.txt", str(edit_root))

    def test_no_match_message(self, edit_root):
        assert "No files found" in find_files("*.py", str(edit_root))

    def test_missing_dir_friendly(self):
        assert "Directory not found" in find_files("*", "/nonexistent/dir/xyz")

    def test_results_are_capped(self, edit_root):
        for i in range(5):
            (edit_root / f"f{i}.md").write_text("", encoding="utf-8")
        result = find_files("*.md", str(edit_root), max_results=2)
        assert "truncated at 2" in result

    def test_output_is_sorted(self, edit_root):
        (edit_root / "z.py").write_text("", encoding="utf-8")
        (edit_root / "a.py").write_text("", encoding="utf-8")
        result = find_files("*.py", str(edit_root))
        assert result.index("a.py") < result.index("z.py")
