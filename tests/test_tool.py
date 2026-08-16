"""Tests for the shared Tool / ToolResult dataclasses (tool.py)."""

from tool import Tool, ToolResult


class TestToolResult:
    def test_defaults(self):
        result = ToolResult(content="ok")
        assert result.content == "ok"
        assert result.details == {}
        assert result.is_error is False

    def test_error_flag_and_details(self):
        result = ToolResult(content="boom", details={"query": "x"}, is_error=True)
        assert result.is_error is True
        assert result.details == {"query": "x"}


class TestTool:
    def test_requires_confirmation_defaults_false(self):
        tool = Tool(name="t", description="d", parameters={}, func=len)
        assert tool.requires_confirmation is False

    def test_ollama_schema(self):
        params = {"type": "object", "properties": {}}
        tool = Tool(
            name="my_tool",
            description="does things",
            parameters=params,
            func=len,
        )
        assert tool.to_ollama_schema() == {
            "type": "function",
            "function": {
                "name": "my_tool",
                "description": "does things",
                "parameters": params,
            },
        }
