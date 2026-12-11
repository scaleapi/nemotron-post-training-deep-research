"""Search tool: Google web search through the Serper API, rendered as the eval's model saw it."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Union

import httpx

from dr_eval.errors import LLMToolException
from dr_eval.tools._cache import local_cached
from dr_eval.tools._common import _coerce_json_list_arg, _env, _fatal_credential_error
from dr_eval.tools.source_gate import is_blocked_url

SERPER_BASE_URL = "https://google.serper.dev"

# The request entry the eval sent for this tool (the original library's utils.get_json_schema(Search()) under
# pydantic 2.13.5). Key order matters: json.dumps of this dict is what the server receives.
SEARCH_JSON_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Perform Google web searches then returns a string of the top search results. Accepts multiple queries.",
        "parameters": {
            "properties": {
                "query": {
                    "anyOf": [{"type": "string"}, {"items": {"type": "string"}, "type": "array"}],
                    "description": "The list of search queries.",
                    "title": "Query",
                }
            },
            "required": ["query"],
            "title": "SearchModel",
            "type": "object",
        },
    },
}


# Port of the original harness's _withheld_note.
def _withheld_note(n: int) -> str:
    """Say that n results were withheld, or say nothing. Names no host."""
    if not n:
        return ""
    return (
        f"\n\n[{n} result(s) withheld for eval integrity] Known mirrors or sources of the "
        "benchmark dataset are blocked during evaluation. Find the answer through independent "
        "web search and reasoning."
    )


# Port of the original harness's _check_serper_credentials.
def _check_serper_credentials(status_code: Optional[int], results: dict) -> None:
    """Raise APICredentialError on a Serper credential or no-credit response."""
    if status_code in {401, 402, 403}:
        _fatal_credential_error(f"Serper API error: HTTP {status_code}")
    msg = (results.get("message") or "").lower()
    if msg.startswith("unauthorized.") or msg == "not enough credits":
        _fatal_credential_error(f"Serper API error: {results.get('message')}")


_serper_client: Optional[httpx.Client] = None
_serper_client_lock = threading.Lock()


# Port of the original harness's _get_serper_client. The
# internal client was an httpx.AsyncClient driven from a background event loop; a sync client with
# the same base URL, timeout and limits sends the same request.
def _get_serper_client(timeout: int = 30) -> httpx.Client:
    """Shared connection-pooled HTTP client for the Serper API."""
    global _serper_client
    if _serper_client is None:
        with _serper_client_lock:
            if _serper_client is None:
                _serper_client = httpx.Client(
                    base_url=SERPER_BASE_URL,
                    timeout=float(timeout),
                    limits=httpx.Limits(
                        max_connections=100,
                        max_keepalive_connections=20,
                        keepalive_expiry=30,
                    ),
                )
    return _serper_client


# Port of the original harness's Search.
@dataclass
class Search:
    """
    Perform Google web searches via Serper API.
    """

    max_retries: int = 5
    timeout: int = 30
    # The gate key (hle / gaia / browsecomp / deepsearchqa), or None for no gate.
    blocked_benchmark: Optional[str] = None

    name = "search"
    json_schema = SEARCH_JSON_SCHEMA

    # Port of tongyi_tools.py:Search._serp_raw_uncached. SERPER_NUM_RESULTS was
    # unset in the eval, so the payload never carries "num".
    def _serp_raw_uncached(self, query: str) -> str:
        def contains_chinese_basic(text: str) -> bool:
            return any("一" <= char <= "鿿" for char in text)

        serper_key = _env("SERPER_API_KEY")
        if not serper_key:
            _fatal_credential_error("`SERPER_API_KEY` must be set to use the search tool.")
        if contains_chinese_basic(query):
            payload = {"q": query, "location": "China", "gl": "cn", "hl": "zh-cn"}
        else:
            payload = {"q": query, "location": "United States", "gl": "us", "hl": "en"}
        headers = {"X-API-KEY": serper_key, "Content-Type": "application/json"}

        client = _get_serper_client(self.timeout)

        status_code = None
        for i in range(self.max_retries):
            try:
                res = client.post("/search", json=payload, headers=headers)
                status_code = res.status_code
                data = res.content
                break
            except Exception:
                if i == self.max_retries - 1:
                    raise LLMToolException("Google search timeout. Please try again later.")
                continue
        # A body that is not JSON raises json.JSONDecodeError here, as it did internally; the
        # loop reports it to the model as "JSONDecodeError: <message>".
        results = json.loads(data.decode("utf-8"))

        _check_serper_credentials(status_code, results)

        # An empty or errored SERP (no "organic" list) raises. An "organic" list that is empty
        # renders as "found 0 results".
        organic = results.get("organic")
        if not isinstance(organic, list):
            raise LLMToolException(
                f"No results found for query: '{query}'. Use a less specific query."
            )
        projected = [
            {
                "title": str(p.get("title") or ""),
                "link": str(p.get("link") or ""),
                "date": str(p.get("date") or ""),
                "source": str(p.get("source") or ""),
                "snippet": str(p.get("snippet") or ""),
            }
            for p in organic
            if isinstance(p, dict)
        ]
        return json.dumps({"organic": projected})

    # Port of tongyi_tools.py:Search._fetch_serp_raw, with the process-local cache
    # (keyed by query) and without the shared cache layer, which was off in the eval. The gate is
    # applied after this, in _format_serp, so a cache hit is still gated.
    @local_cached("serper_search", ["query"])
    def _fetch_serp_raw(self, query: str) -> str:
        return self._serp_raw_uncached(query)

    # Port of tongyi_tools.py:Search._format_serp. The item guard was off.
    def _format_serp(self, query: str, results: dict) -> str:
        """Apply the source gate and render."""
        web_snippets = list()
        idx = 0
        withheld = 0
        for page in results.get("organic") or []:
            if not isinstance(page, dict):
                continue
            # Counted, because the survivors are renumbered and the header states a total.
            if is_blocked_url(page.get("link", ""), self.blocked_benchmark):
                withheld += 1
                continue
            idx += 1
            date_published = ""
            if page.get("date"):
                date_published = "\nDate published: " + str(page.get("date") or "")

            source = ""
            if page.get("source"):
                source = "\nSource: " + str(page.get("source") or "")

            snippet = ""
            if page.get("snippet"):
                snippet = "\n" + str(page.get("snippet") or "")

            redacted_version = (
                f"{idx}. [{page.get('title', '')}]({page.get('link', '')})"
                f"{date_published}{source}\n{snippet}"
            )
            redacted_version = redacted_version.replace("Your browser can't play this video.", "")
            web_snippets.append(redacted_version)

        content = (
            f"A Google search for '{query}' found {len(web_snippets)} results:\n\n## Web Results\n"
            + "\n\n".join(web_snippets)
            + _withheld_note(withheld)
        )
        return content

    # Port of tongyi_tools.py:Search.search_with_serp. With no cache the raw value
    # is always the JSON written above, so the legacy rendered-entry branch is not reachable.
    def search_with_serp(self, query: str) -> str:
        """Search with the Serper API. The source gate runs on every call."""
        raw = self._fetch_serp_raw(query)
        try:
            results = json.loads(raw)
        except ValueError as e:
            raise LLMToolException(f"Malformed cached SERP for '{query}': {e}") from e
        if not isinstance(results, dict):
            raise LLMToolException(f"Malformed cached SERP for '{query}': not an object")
        return self._format_serp(query, results)

    def __call__(self, query: Union[str, List[str]]) -> str:
        """
        Perform Google web searches then returns a string of the top search results. Accepts multiple queries.
        Args:
            query: The list of search queries.
        """
        # The internal tool routed each query through _search_with_unquoted_retry, which is a
        # pass-through unless SEARCH_RETRY_UNQUOTED is set. It was unset in the eval (the eval's
        # unquoted retry is the loop's DR_SEARCH_RETRY_UNQUOTED rule), so it is not ported.
        query = _coerce_json_list_arg(query)
        if isinstance(query, str):
            response = self.search_with_serp(query)
        elif isinstance(query, list):
            if not query:
                return "No search queries provided."
            with ThreadPoolExecutor(max_workers=min(len(query), 5)) as executor:
                responses = list(executor.map(self.search_with_serp, query))
            response = "\n=======\n".join(responses)
        else:
            raise LLMToolException("Invalid input: `query` must be a string or list of strings.")

        return response
