"""Tests for the remaining pure helpers in tools.py.

save_note / read_notes / load_skill write inside the sandbox root
(EDIT_ROOT), like edit_file: the `edit_root` fixture (conftest.py) repoints
tools.EDIT_ROOT to a throwaway temp dir, so the real repo (notes.txt,
skills/) is never touched.
"""

import re

import pytest

from tools import (
    calculate,
    calculate_total,
    get_current_time,
    load_skill,
    read_notes,
    save_note,
)


class TestCalculateTotal:
    def test_basic_multiplication(self):
        assert calculate_total(2.5, 4) == 10.0

    def test_zero_quantity(self):
        assert calculate_total(9.99, 0) == 0.0

    def test_returns_float(self):
        # With a float price the result is a float; with two ints Python
        # returns an int, so the test uses a float input on purpose.
        assert isinstance(calculate_total(3.5, 2), float)


class TestCalculate:
    def test_operator_precedence(self):
        assert calculate("2 + 3 * 4") == "14"
        assert calculate("(2 + 3) * 4") == "20"

    def test_division_and_modulo(self):
        assert calculate("10 / 4") == "2.5"
        assert calculate("10 // 4") == "2"
        assert calculate("10 % 3") == "1"
        assert calculate("2 ** 10") == "1024"

    def test_unary_and_negative_results(self):
        assert calculate("-5 + 3") == "-2"
        assert calculate("+5") == "5"

    def test_whitelisted_functions(self):
        assert calculate("sqrt(16)") == "4"
        assert calculate("sin(0)") == "0"
        assert calculate("floor(3.7)") == "3"
        assert calculate("ceil(3.2)") == "4"

    def test_constants(self):
        assert calculate("pi") == "3.141592653589793"
        assert calculate("e") == "2.718281828459045"

    def test_result_is_always_a_string(self):
        # The model receives a string to react to, never a bare number.
        assert isinstance(calculate("1 + 1"), str)
        assert isinstance(calculate("2 +"), str)

    def test_division_by_zero_returns_error_string(self):
        # Errors are returned as strings, never raised (file convention).
        assert "Invalid expression" in calculate("1 / 0")

    @pytest.mark.parametrize(
        "expr",
        [
            "2 +",                       # incomplete syntax
            "foo(1)",                    # unknown function
            "__import__('os')",          # injection attempt
            "open('/etc/passwd')",       # injection attempt (builtin file open)
            "os.system('ls')",           # injection attempt (attribute access)
            "os.getcwd()",               # injection attempt (attribute access)
            "().__class__",              # attribute access
            "'x' * 3",                   # string constant
            "[1, 2, 3]",                 # list literal
            "lambda x: x",               # lambda
            "x = 5",                     # not an expression
        ],
    )
    def test_rejects_unsafe_input(self, expr):
        # Every invalid/unsafe expression must come back as an error STRING
        # (so the model can react), never raise and never execute.
        result = calculate(expr)
        assert isinstance(result, str)
        assert "Invalid expression" in result


class TestGetCurrentTime:
    def test_hh_mm_ss_format(self):
        assert re.fullmatch(r"\d{2}:\d{2}:\d{2}", get_current_time())


class TestSaveReadNotes:
    def test_roundtrip(self, edit_root):
        save_note("hello")
        save_note("world")
        assert read_notes() == "hello\nworld\n"
        # The file lands inside the sandbox root, not the CWD.
        assert (edit_root / "notes.txt").read_text(encoding="utf-8") == "hello\nworld\n"

    def test_read_notes_without_file(self, edit_root):
        assert read_notes() == "There are no saved notes."


class TestLoadSkill:
    def test_loads_skill_content(self, edit_root):
        (edit_root / "skills").mkdir()
        (edit_root / "skills" / "demo.md").write_text("# Demo", encoding="utf-8")
        assert load_skill("demo") == "# Demo"

    def test_missing_skill(self, edit_root):
        assert load_skill("nope") == "Skill not found: nope"

    @pytest.mark.parametrize("name", ["../notes.txt", "../../etc/passwd", "/etc/passwd"])
    def test_rejects_escaping_skill_names(self, name, edit_root):
        assert "Invalid skill name" in load_skill(name)
