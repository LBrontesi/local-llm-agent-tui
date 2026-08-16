"""Internet search tool via DuckDuckGo, WITHOUT an API key.

Why DuckDuckGo? It offers an HTML endpoint (the regular results page)
accessible for free without an account: just make an HTTP request with the
query and read the HTML. No key, no cost, no API rate limit.

Structure: the tool is an instance of the `Tool` dataclass defined in tool.py.
The function that does the real work is `_search_web`; it is registered in the
`func` field of the Tool and called by the agent loop in agent.py when the
model asks for "search_web".

Flow when the model calls the tool:
1. The model asks for search_web(query="...", max_results=5);
2. agent.py runs search_tool.func(query="...", max_results=5);
3. `_search_web` requests DuckDuckGo, parses the HTML with HTMLParser
   (standard library, ZERO new dependencies) and returns a ToolResult:
   - success -> content = "title | URL | snippet" lines, one per result;
   - error   -> content = error message, is_error=True.
"""

import re
import httpx
from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urlsplit

from tool import Tool, ToolResult


def _decode_url(href: str) -> str:
    """Turn a DuckDuckGo href into the result's real URL.

    The links on the results page do not point directly at the site: they are
    redirects like `//duckduckgo.com/l/?uddg=<URL-encoded>&rut=...`.
    We extract the `uddg` parameter and decode it, so the model receives the
    real URL (e.g. https://github.com/...). If for some reason the URL is not
    a redirect, we return it as-is.
    """
    query = urlsplit(href).query          # keep only "uddg=...&rut=..."
    uddg = parse_qs(query).get("uddg")    # value of the uddg parameter
    if uddg:
        # parse_qs already decodes the percent-encoding, but an extra unquote
        # does not hurt (it handles double-encoded URLs).
        return unquote(uddg[0])
    return href


def _clean_text(text: str) -> str:
    r"""Collapse the whitespace of the text extracted from the HTML.

    The source HTML has newlines and indentation between tags: when the parser
    reads a result's text, useless spaces and newlines can sneak in. The "\s+"
    -> " " regex compresses them into a single space, and the `.strip()` removes
    the ones at the start and end. (Raw docstring to avoid the warning about
    escape sequences like "\s".)
    """
    return re.sub(r"\s+", " ", text).strip()


class DuckDuckGoParser(HTMLParser):
    """Minimal parser for the DuckDuckGo results page.

    Why write a parser by hand instead of using BeautifulSoup? To avoid adding
    dependencies: `HTMLParser` is in the standard library. We only need two CSS
    classes of the results page:
    - `result__a`:       the link to the result's title (contains the URL);
    - `result__snippet`: the link with the content summary.

    How HTMLParser works: when the parser meets an opening tag it calls
    `handle_starttag`, when it meets text it calls `handle_data`, when it finds
    a closing tag it calls `handle_endtag`. We use the `class` attribute of the
    <a> tag to understand "this is a result", and a state variable
    (_in_snippet) to know whether the text we are reading is the title or the
    snippet.
    """

    def __init__(self):
        super().__init__()
        self.results = []         # list of dicts: {"title", "url", "snippet"}
        self._current = None      # the result we are building right now
        self._in_title = False    # True while we are reading the title
        self._in_snippet = False  # True while we are reading the snippet

    def handle_starttag(self, tag, attrs):
        # `attrs` is a list of (name, value) pairs: we turn it into a dict so
        # "class" -> "result__a ..." can be read with a single key lookup.
        attrs_dict = dict(attrs)
        class_name = attrs_dict.get("class", "")

        if tag == "a" and "result__a" in class_name:
            # Found a result title: start a new dict. The URL (href) is saved
            # right away; title and snippet fill in as the parser reads text.
            self._current = {
                "title": "",
                "url": _decode_url(attrs_dict.get("href", "")),
                "snippet": "",
            }
            self._in_title = True
        elif tag == "a" and self._current and "result__snippet" in class_name:
            # Found the snippet link: from now on the text we read belongs to
            # the snippet, not the title.
            self._in_title = False
            self._in_snippet = True

    def handle_data(self, data):
        # Depends on the state we are in:
        if self._in_title:
            # We are reading the TITLE text of the current result.
            self._current["title"] += data
        elif self._in_snippet:
            # We are reading the SNIPPET text.
            self._current["snippet"] += data

    def handle_endtag(self, tag):
        if tag == "a" and self._in_title:
            # Title link closed: no more text in the title.
            self._in_title = False
        elif tag == "a" and self._in_snippet:
            # Snippet link closed: the result is complete, we archive it and
            # start from scratch for the next one.
            self._in_snippet = False
            if self._current:
                self.results.append(self._current)
                self._current = None


def _search_web(query: str, max_results: int = 5) -> ToolResult:
    """Run the DuckDuckGo search and return a structured ToolResult.

    - `query`: the search string (e.g. "latest italy news").
    - `max_results`: the maximum number of results to include in the final text.

    Always returns a ToolResult, never raises: if something goes wrong the agent
    loop must not crash, it must be able to show the error to the model. This is
    Pi's "throw / is_error" pattern.
    """
    url = "https://html.duckduckgo.com/html/"
    params = {"q": query}

    try:
        # A "real" browser User-Agent: DuckDuckGo rejects requests that do not
        # have a recognizable User-Agent. `timeout=10` keeps the loop from
        # hanging forever if the network is slow.
        response = httpx.get(
            url,
            params=params,
            timeout=10,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0 Safari/537.36"
                ),
            },
        )
        # 4xx/5xx (page not found, server errors...) -> raise an exception.
        response.raise_for_status()
    except httpx.HTTPError as error:
        # Network or HTTP error: return a ToolResult with is_error=True. The
        # model receives a clear message and can ask the user to retry or
        # change the question.
        return ToolResult(
            content=f"Search failed: {error}",
            details={"query": query, "error": str(error)},
            is_error=True,
        )

    # Parse the results page HTML and keep only the first max_results. We also
    # discard the ads: their URL goes through duckduckgo.com/y.js with an
    # ad_domain parameter (e.g. "ad_domain=udemy.com"), so they are easy to
    # recognize and exclude from the results shown to the model.
    parser = DuckDuckGoParser()
    parser.feed(response.text)
    results = [
        result
        for result in parser.results
        if "ad_domain=" not in result["url"]
    ][:max_results]

    if not results:
        # No results is NOT an error: it is a valid outcome (query too specific
        # or too rare). The model understands that and can phrase the search
        # differently.
        return ToolResult(
            content="No results found.",
            details={"query": query},
        )

    # Build the text readable by the model: one line per result. The
    # "title | URL | snippet" format on a single line makes it easy for the
    # model to tell the three fields apart without a JSON format to parse.
    lines = []
    for result in results:
        title = _clean_text(result["title"]) or "(no title)"
        url = _clean_text(result["url"])
        snippet = _clean_text(result["snippet"])
        lines.append(f"{title} | {url} | {snippet}")

    # Success: the text goes to the model, the metadata (query, count) stays
    # in the details for the loop's log.
    return ToolResult(
        content="\n".join(lines),
        details={"query": query, "results_count": len(results)},
    )


# The actual tool: a Tool instance with an EXPLICIT schema. Note the difference
# from the tools in tools.py: here `parameters` is written by hand (name, type,
# description, required-ness) instead of being inferred from the type hints.
# The harness sends this exact schema to the model.
search_tool = Tool(
    name="search_web",
    description=(
        "Search the internet for a query and return the top results "
        "as 'title | URL | snippet' lines."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results to return (default 5).",
            },
        },
        "required": ["query"],
    },
    func=_search_web,
)
