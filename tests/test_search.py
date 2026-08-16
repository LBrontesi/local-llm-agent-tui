"""Tests for the DuckDuckGo search tool (search.py).

The parser and URL decoding are pure string logic, tested here with a
synthetic HTML page: no network access needed.
"""

from search import (
    DuckDuckGoParser,
    _clean_text,
    _decode_url,
    _search_web,
    search_tool,
)

# Two full results (title + snippet) plus an unrelated link.
SAMPLE_HTML = """
<html><body>
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&rut=abc">Example Title</a>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&rut=abc">A short snippet</a>
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fother&rut=def">Second Title</a>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fother&rut=def">Second snippet text</a>
  <a class="nav" href="https://duckduckgo.com/">next</a>
</body></html>
"""


class TestDecodeUrl:
    def test_decodes_redirect_href(self):
        href = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fgithub.com%2Fx&rut=123"
        assert _decode_url(href) == "https://github.com/x"

    def test_returns_href_when_not_a_redirect(self):
        assert _decode_url("https://plain.example.org") == "https://plain.example.org"


class TestCleanText:
    def test_collapses_whitespace(self):
        assert _clean_text("a\n\t  b   c ") == "a b c"

    def test_strips_edges(self):
        assert _clean_text("   padded   ") == "padded"


class TestDuckDuckGoParser:
    def test_parses_title_url_snippet(self):
        parser = DuckDuckGoParser()
        parser.feed(SAMPLE_HTML)
        assert len(parser.results) == 2
        first = parser.results[0]
        assert first["title"] == "Example Title"
        assert first["url"] == "https://example.com/page"
        assert first["snippet"] == "A short snippet"
        assert parser.results[1]["title"] == "Second Title"
        assert parser.results[1]["url"] == "https://example.org/other"

    def test_ignores_unrelated_links(self):
        parser = DuckDuckGoParser()
        parser.feed('<a class="nav" href="https://duckduckgo.com/">next</a>')
        assert parser.results == []

    def test_title_without_snippet_is_dropped(self):
        # Current parser behavior: a result is finalized only when its snippet
        # link closes, so a title-only result never lands in `results`.
        parser = DuckDuckGoParser()
        parser.feed('<a class="result__a" href="https://x.example">Title</a>')
        assert parser.results == []


class TestSearchToolSchema:
    def test_name_and_function(self):
        assert search_tool.name == "search_web"
        assert search_tool.func is _search_web

    def test_query_is_required(self):
        assert search_tool.parameters["required"] == ["query"]

    def test_ollama_schema_shape(self):
        schema = search_tool.to_ollama_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "search_web"
        assert schema["function"]["parameters"] is search_tool.parameters
