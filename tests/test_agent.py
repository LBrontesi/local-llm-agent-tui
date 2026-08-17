"""Unit tests for pure helpers in agent_qwen.py.

Covers the diff renderer with line numbers and the streaming chat call (_chat)
exercised against a fake httpx stream — in particular that reasoning_content
never leaks into the returned message (CONTEXT_WINDOW.md 2.1).
"""

from rich.text import Text

import agent_qwen
from tools import EditProposal


class TestRenderDiff:
    """_render_diff: colored diff + (added, removed) counts."""

    def test_new_file_counts_all_lines_as_added(self):
        prop = EditProposal(path="/sandbox/new.txt", old_content="", new_content="a\nb\n")
        text, added, removed = agent_qwen._render_diff(prop)
        assert added == 2
        assert removed == 0
        # Line numbers start at 1 in the new file.
        assert "   1 +a" in text
        assert "   2 +b" in text

    def test_single_line_replacement_numbers_and_counts(self):
        prop = EditProposal(
            path="/sandbox/f.txt",
            old_content="one\ntwo\nthree\n",
            new_content="one\nTWO\nthree\n",
        )
        text, added, removed = agent_qwen._render_diff(prop)
        assert added == 1
        assert removed == 1
        # The replaced line is line 2 in BOTH old and new file (the context
        # lines "one"/"three" occupy positions 1 and 3 in both files).
        assert "   2 -two" in text
        assert "   2 +TWO" in text

    def test_multiple_hunks_reset_line_numbers(self):
        old_content = "".join(f"a{i}\n" for i in range(10))
        new_content = "".join((f"a{i}\n" if i not in (2, 7) else f"CHANGED{i}\n") for i in range(10))
        prop = EditProposal(path="/sandbox/f.txt", old_content=old_content, new_content=new_content)
        text, added, removed = agent_qwen._render_diff(prop)
        assert added == 2
        assert removed == 2
        assert "   3 -a2" in text and "   3 +CHANGED2" in text
        assert "   8 -a7" in text and "   8 +CHANGED7" in text

    def test_brackets_in_content_are_escaped(self):
        # A literal "[" in file content must never be parsed as Rich markup.
        prop = EditProposal(path="/sandbox/f.txt", old_content="a[b\n", new_content="a[b\nc]\n")
        text, added, removed = agent_qwen._render_diff(prop)
        assert added == 1
        # The whole output must be valid Rich markup (would raise MarkupError).
        Text.from_markup(text)


class TestFunctionToSchema:
    """_function_to_schema: the JSON schema the model sees for each tool."""

    def test_read_file_advertises_optional_integer_range(self):
        from tools import read_file

        schema = agent_qwen._function_to_schema(read_file)
        params = schema["function"]["parameters"]
        props = params["properties"]
        # Optional params (defaults) must not be required...
        assert params["required"] == ["path"]
        # ...and `int | None` must unwrap to "integer", not "string".
        assert props["start_line"]["type"] == "integer"
        assert props["end_line"]["type"] == "integer"


class TestCommands:
    def test_command_list_includes_debug_toggle(self):
        commands = {command for command, _ in agent_qwen.COMMANDS}
        assert commands == {"/think", "/debug", "/code", "/plan", "/exit", "/new"}


class TestChatThinking:
    """Thinking is displayed but never returned in the history message."""

    _EVENTS = [
        '{"message":{"role":"assistant","content":"","thinking":"Let me think carefully. "},"done":false}',
        '{"message":{"role":"assistant","content":"Hello there"},"done":false}',
        '{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}',
    ]

    def _patch_httpx(self, monkeypatch):
        """Replace the native Ollama stream with a deterministic fake."""
        import types

        captured = {}

        class FakeResponse:
            def raise_for_status(self):
                return None

            def iter_lines(self):
                yield from TestChatThinking._EVENTS

        class FakeStream:
            def __init__(self, *args, **kwargs):
                captured["body"] = kwargs["json"]

            def __enter__(self):
                return FakeResponse()

            def __exit__(self, *exc):
                return False

        fake_httpx = types.ModuleType("fake_httpx")
        fake_httpx.stream = FakeStream
        monkeypatch.setattr(agent_qwen, "httpx", fake_httpx)
        return captured

    def test_message_has_no_reasoning_content(self, monkeypatch):
        captured = self._patch_httpx(monkeypatch)

        message, finish_reason = agent_qwen._chat(
            [{"role": "user", "content": "hi"}],
            [],
            on_content=lambda _: None,
            on_reasoning=lambda _: None,
        )

        assert message["content"] == "Hello there"
        assert "reasoning_content" not in message
        assert finish_reason == "stop"
        assert captured["body"]["model"] == "qwen3.5:9b"
        assert captured["body"]["options"] == {"num_ctx": 8192}
        assert captured["body"]["think"] is False

    def test_on_reasoning_callback_still_fires(self, monkeypatch):
        self._patch_httpx(monkeypatch)
        reasoning_fragments = []

        agent_qwen._chat(
            [{"role": "user", "content": "hi"}],
            [],
            on_reasoning=reasoning_fragments.append,
        )

        assert reasoning_fragments == ["Let me think carefully. "]

    def test_thinking_toggle_is_sent_to_ollama(self, monkeypatch):
        captured = self._patch_httpx(monkeypatch)
        monkeypatch.setattr(agent_qwen, "THINKING_ENABLED", True)

        agent_qwen._chat([{"role": "user", "content": "hi"}], [])

        assert captured["body"]["think"] is True


class TestChatOllamaNative:
    """_chat() native Ollama NDJSON stream parsing.

    Ollama's /api/chat streams bare JSON objects (no "data:" prefix), the CoT
    in `message.thinking`, tool-call arguments as decoded OBJECTS, and the
    end-of-stream flag as `done` + `done_reason`. The returned message must
    still use the OpenAI shape so the rest of the agent loop doesn't change.
    """

    _EVENTS = [
        '{"message":{"role":"assistant","content":"","thinking":"Plan first. "},"done":false}',
        '{"message":{"role":"assistant","content":"Hello "},"done":false}',
        '{"message":{"role":"assistant","content":"there","tool_calls":[{"id":"c1","function":{"index":0,"name":"run_shell","arguments":{"command":"ls"}}}]},"done":false}',
        '{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}',
    ]

    def _patch_httpx(self, monkeypatch):
        import types

        class FakeResponse:
            def raise_for_status(self):
                return None

            def iter_lines(self):
                yield from TestChatOllamaNative._EVENTS

        class FakeStream:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return FakeResponse()

            def __exit__(self, *exc):
                return False

        fake_httpx = types.ModuleType("fake_httpx")
        fake_httpx.stream = FakeStream
        monkeypatch.setattr(agent_qwen, "httpx", fake_httpx)

    def test_native_stream_parsed_to_openai_shape(self, monkeypatch):
        self._patch_httpx(monkeypatch)
        reasoning = []

        message, finish_reason = agent_qwen._chat(
            [{"role": "user", "content": "hi"}],
            [],
            on_reasoning=reasoning.append,
        )

        assert message["content"] == "Hello there"
        assert "reasoning_content" not in message
        assert reasoning == ["Plan first. "]
        assert finish_reason == "stop"
        # Tool-call arguments arrive as a decoded object and must be re-encoded
        # as a JSON string to keep the OpenAI contract the caller expects.
        assert message["tool_calls"] == [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "run_shell", "arguments": '{"command": "ls"}'},
            }
        ]

    def test_tool_arguments_are_objects_in_ollama_request(self, monkeypatch):
        import types

        captured = {}

        class FakeResponse:
            def raise_for_status(self):
                return None

            def iter_lines(self):
                yield from TestChatOllamaNative._EVENTS

        class FakeStream:
            def __init__(self, *args, **kwargs):
                captured["body"] = kwargs["json"]

            def __enter__(self):
                return FakeResponse()

            def __exit__(self, *exc):
                return False

        fake_httpx = types.ModuleType("fake_httpx")
        fake_httpx.stream = FakeStream
        monkeypatch.setattr(agent_qwen, "httpx", fake_httpx)

        history = [
            {"role": "user", "content": "list files"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "list_files",
                        "arguments": '{"path": "."}',
                    },
                }],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "agent_qwen.py"},
        ]

        agent_qwen._chat(history, [])

        sent_call = captured["body"]["messages"][1]["tool_calls"][0]
        assert sent_call["function"]["arguments"] == {"path": "."}
        # Normalization is only for the provider request; history stays in the
        # shape consumed by the rest of the agent loop.
        assert history[1]["tool_calls"][0]["function"]["arguments"] == '{"path": "."}'


class TestChatTrace:
    """_chat trace callbacks expose the provider request and stream summary."""

    def test_trace_contains_request_chunks_and_assembled_response(self, monkeypatch):
        import types

        events = []

        class FakeResponse:
            status_code = 200
            headers = {"content-type": "application/x-ndjson"}

            def raise_for_status(self):
                return None

            def iter_lines(self):
                yield '{"message":{"role":"assistant","content":"Hi","thinking":"Plan first. "},"done":false}'
                yield '{"message":{"role":"assistant","content":"!"},"done":true,"done_reason":"stop"}'

        class FakeStream:
            def __init__(self, *args, **kwargs):
                self.body = kwargs["json"]

            def __enter__(self):
                return FakeResponse()

            def __exit__(self, *exc):
                return False

        fake_httpx = types.ModuleType("fake_httpx")
        fake_httpx.stream = FakeStream
        monkeypatch.setattr(agent_qwen, "httpx", fake_httpx)

        message, finish_reason = agent_qwen._chat(
            [{"role": "user", "content": "show [this]"}],
            [{"type": "function", "function": {"name": "read_file"}}],
            on_trace=lambda event, payload: events.append((event, payload)),
        )

        assert message["content"] == "Hi!"
        assert finish_reason == "stop"
        assert [event for event, _ in events] == [
            "model_request",
            "http_response",
            "model_response_stream_summary",
            "model_response_complete",
        ]
        request = events[0][1]
        assert request["body"]["messages"] == [{"role": "user", "content": "show [this]"}]
        assert request["body"]["tools"] == {
            "hidden": True,
            "count": 1,
            "names": ["read_file"],
        }
        assert events[2][1]["chunk_count"] == 2
        assert events[2][1]["bytes"] > 0
        assert events[2][1]["parse_error_count"] == 0
        assert events[-1][1]["thinking"] == "Plan first. "
        assert events[-1][1] == {
            "message": message,
            "thinking": "Plan first. ",
            "finish_reason": "stop",
        }


class TestBuildEditorInput:
    """_build_editor_input: editor's first input with/without a user request."""

    def test_plan_only(self):
        result = agent_qwen._build_editor_input("Step 1\nStep 2")
        assert result == "Plan:\nStep 1\nStep 2"

    def test_plan_with_user_request(self):
        result = agent_qwen._build_editor_input("Step 1\nStep 2", "implement 6")
        # The user's message comes FIRST so the editor sees the original
        # instruction before the plan it must follow.
        assert result == "User request:\nimplement 6\n\nPlan:\nStep 1\nStep 2"

    def test_empty_user_request_is_ignored(self):
        result = agent_qwen._build_editor_input("Step 1", "")
        assert result == "Plan:\nStep 1"
