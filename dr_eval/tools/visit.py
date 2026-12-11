"""Visit tool: read pages through Jina Reader and summarize them for the call's goal.

The summarizer is any OpenAI-compatible chat endpoint: SUMMARY_API_BASE, SUMMARY_API_KEY and
SUMMARY_MODEL_NAME. It is sampled at temperature 0.7, so its text is not reproducible run to run.
Only the configuration the eval ran is ported: a 12,000-word head-and-tail cut of the page, one
summarizer request, the character-sliced shrink ladder and the JSON parse retries.
"""

import json
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import List, Optional, Union

import httpx
import tiktoken
from openai import OpenAI

from dr_eval.errors import APICredentialError, LLMToolException
from dr_eval.tools._cache import local_cached
from dr_eval.tools._common import (
    _challenge_signature,
    _coerce_json_list_arg,
    _env,
    _fatal_credential_error,
)
from dr_eval.tools.source_gate import BLOCKED_NOTICE, is_blocked_url

logger = logging.getLogger(__name__)

JINA_READER_URL = "https://r.jina.ai/"

# The request entry the eval sent for this tool (the original library's utils.get_json_schema(Visit()) under
# pydantic 2.13.5). Key order matters: json.dumps of this dict is what the server receives.
VISIT_JSON_SCHEMA = {
    "type": "function",
    "function": {
        "name": "visit",
        "description": "Visit webpage(s) and return the summary of the content.",
        "parameters": {
            "properties": {
                "url": {
                    "anyOf": [{"type": "string"}, {"items": {"type": "string"}, "type": "array"}],
                    "description": "The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs.",
                    "title": "Url",
                },
                "goal": {
                    "description": "The specific information goal for visiting webpage(s).",
                    "title": "Goal",
                    "type": "string",
                },
            },
            "required": ["url", "goal"],
            "title": "VisitModel",
            "type": "object",
        },
    },
}

# Port of tongyi_tools.py:_SUMMARY_MAX_CONCURRENCY / _summary_semaphore (default 32).
# Bounds concurrent summarizer requests across the process. Not visible to the model.
_SUMMARY_MAX_CONCURRENCY = 32
_summary_semaphore = threading.Semaphore(_SUMMARY_MAX_CONCURRENCY)

# Port of tongyi_tools.py:_PERMANENT_HTTP_STATUSES. Per-URL failures no retry fixes.
_PERMANENT_HTTP_STATUSES = frozenset({400, 404, 405, 410, 451})

# Port of tongyi_tools.py:truncate_to_tokens. Not on the eval's visit path (that
# path cuts by words); kept because the internal module exported it.
def truncate_to_tokens(text: str, max_tokens: int = 95000) -> str:
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    truncated_tokens = tokens[:max_tokens]
    return encoding.decode(truncated_tokens)


# Port of tongyi_tools.py:truncate_to_words.
def truncate_to_words(text: str, max_words: int) -> str:
    """Truncate content to max_words, keeping the beginning AND end (drop the middle)."""
    words = text.split()
    if len(words) <= max_words:
        return text
    if max_words <= 0:
        return ""
    half = max_words // 2
    if half == 0:
        return " ".join(words[:max_words])
    return " ".join(words[:half]) + " ... " + " ".join(words[-half:])


# Port of tongyi_tools.py:EXTRACTOR_PROMPT (verbatim, typos included).
EXTRACTOR_PROMPT = """Please process the following webpage content and user goal to extract relevant information:

## **Webpage Content**
{webpage_content}

## **User Goal**
{goal}

## **Task Guidelines**
1. **Content Scanning for Rational**: Locate the **specific sections/data** directly related to the user's goal within the webpage content
2. **Key Extraction for Evidence**: Identify and extract the **most relevant information** from the content, you never miss any important information, output the **full original context** of the content as far as possible, it can be more than three paragraphs.
3. **Summary Output for Summary**: Organize into a concise paragraph with logical flow, prioritizing clarity and judge the contribution of the information to the goal.

**Final Output Format using JSON format has "rational", "evidence", "summary" feilds**
"""

# Port of tongyi_tools.py: the eval's default input cap (no VISIT_SUMMARY_* knob set).
SUMMARY_INPUT_MAX_WORDS = 12000


def _raise_if_summary_credential_error(exc: Exception) -> None:
    """Raise APICredentialError when the summarizer rejects the key or the account has no credit,
    as the Serper and Jina paths do, so the run stops instead of turning every visit into a page
    failure. Not in the eval: there these errors were retried like any other, then the summary was
    empty. A run with working keys never reaches this."""
    status = getattr(exc, "status_code", None)
    if status in (401, 402, 403):
        _fatal_credential_error(f"summarizer API error: HTTP {status}")
    if status == 429 and "insufficient_quota" in str(getattr(exc, "body", None) or exc):
        _fatal_credential_error("summarizer API error: HTTP 429 insufficient_quota")


# Port of tongyi_tools.py:Visit.
@dataclass
class Visit:
    """
    Visit webpage(s) and return summarized content.
    """

    jina_readpage_max_retries: int = 3
    jina_readpage_timeout: int = 30
    html_readpage_max_attempts: int = 1
    visit_server_max_retries: int = 1
    visit_server_timeout: int = 30
    # The gate key (hle / gaia / browsecomp / deepsearchqa), or None for no gate.
    blocked_benchmark: Optional[str] = None
    # The summarizer's retry ladder (the eval's values). On a reply shorter than 10 characters, retry
    # on the first summary_shrink_factor of the characters summary_shrink_retries times, then on the
    # first summary_fallback_chars characters. Then up to summary_parse_retries JSON parse retries.
    summary_shrink_retries: int = 3
    summary_shrink_factor: float = 0.7
    summary_fallback_chars: int = 25000
    summary_parse_retries: int = 3

    _summary_client: Optional[OpenAI] = field(default=None, repr=False)
    _jina_client: Optional[httpx.Client] = field(default=None, repr=False)

    name = "visit"
    json_schema = VISIT_JSON_SCHEMA

    # Port of tongyi_tools.py:Visit._get_jina_client (sync client, same settings).
    def _get_jina_client(self) -> httpx.Client:
        if self._jina_client is None:
            self._jina_client = httpx.Client(
                timeout=float(self.jina_readpage_timeout),
                limits=httpx.Limits(
                    max_connections=100,
                    max_keepalive_connections=20,
                    keepalive_expiry=30,
                ),
            )
        return self._jina_client

    # Port of tongyi_tools.py:Visit._get_summary_client.
    def _get_summary_client(self) -> OpenAI:
        if self._summary_client is None:
            api_key = _env("SUMMARY_API_KEY")
            url_llm = _env("SUMMARY_API_BASE")
            if not api_key or not url_llm:
                _fatal_credential_error(
                    "`SUMMARY_API_KEY` and `SUMMARY_API_BASE` must be set to use summarization."
                )
            self._summary_client = OpenAI(
                api_key=api_key,
                base_url=url_llm,
                timeout=self.visit_server_timeout,
            )
        return self._summary_client

    # Port of tongyi_tools.py:Visit._soft_failure_response.
    @staticmethod
    def _soft_failure_response(url: str, goal: str) -> str:
        """The text the model gets when a page could not be read or summarized."""
        return (
            f"The useful information in {url} for user goal {goal} as follows: \n\n"
            "Evidence in page: \n"
            "The provided webpage content could not be accessed. Please check the URL or file format.\n\n"
            "Summary: \n"
            "The webpage content could not be processed, and therefore, no information is available.\n\n"
        )

    # Port of tongyi_tools.py:Visit._readpage_jina_safe.
    def _readpage_jina_safe(self, url: str, goal: str) -> str:
        """readpage_jina for the list path: a failure becomes the soft-failure text."""
        if is_blocked_url(url, self.blocked_benchmark):
            return BLOCKED_NOTICE
        try:
            return self.readpage_jina(url, goal)
        except APICredentialError:
            raise
        except Exception:
            return self._soft_failure_response(url, goal)

    def __call__(self, url: Union[str, List[str]], goal: str) -> str:
        """
        Visit webpage(s) and return the summary of the content.
        Args:
            url: The URL(s) of the webpage(s) to visit. Can be a single URL or an array of URLs.
            goal: The specific information goal for visiting webpage(s).
        """
        if not url or not goal:
            raise LLMToolException("Invalid input: `url` and `goal` are required.")

        url = _coerce_json_list_arg(url)
        if isinstance(url, str):
            if is_blocked_url(url, self.blocked_benchmark):
                response = BLOCKED_NOTICE
            else:
                try:
                    response = self.readpage_jina(url, goal)
                except APICredentialError:
                    raise
                except Exception:
                    response = self._soft_failure_response(url, goal)
        elif isinstance(url, list):
            if not url:
                return "No URLs provided."

            def _timeout_response(u: str) -> str:
                r = "The useful information in {url} for user goal {goal} as follows: \n\n".format(
                    url=u, goal=goal
                )
                r += (
                    "Evidence in page: \n"
                    + "The provided webpage content could not be accessed. Please check the URL or file format."
                    + "\n\n"
                )
                r += (
                    "Summary: \n"
                    + "The webpage content could not be processed, and therefore, no information is available."
                    + "\n\n"
                )
                return r

            with ThreadPoolExecutor(max_workers=min(len(url), 5)) as executor:
                results = []
                it = executor.map(
                    lambda u: self._readpage_jina_safe(u, goal),
                    url,
                    timeout=900,
                )
                try:
                    for result in it:
                        results.append(result)
                except FuturesTimeoutError:
                    for u in url[len(results) :]:
                        results.append(_timeout_response(u))
            response = "\n=======\n".join(results)
        else:
            raise LLMToolException("Invalid input: `url` must be a string or list of strings.")

        return response.strip()

    # Port of tongyi_tools.py:Visit.call_server. SUMMARY_FORCE_JSON was unset.
    def call_server(self, msgs, max_retries=5):
        client = self._get_summary_client()
        model_name = _env("SUMMARY_MODEL_NAME")
        if not model_name:
            _fatal_credential_error("`SUMMARY_MODEL_NAME` must be set to use summarization.")
        for attempt in range(max_retries):
            try:
                with _summary_semaphore:
                    chat_response = client.chat.completions.create(
                        model=model_name, messages=msgs, temperature=0.7
                    )
                content = chat_response.choices[0].message.content
                if content:
                    try:
                        json.loads(content)
                    except Exception:
                        left = content.find("{")
                        right = content.rfind("}")
                        if left != -1 and right != -1 and left <= right:
                            content = content[left : right + 1]
                    return content
            except Exception as exc:
                _raise_if_summary_credential_error(exc)
                if attempt == (max_retries - 1):
                    return ""
                # Exponential backoff with full jitter, capped at 8 s.
                time.sleep(random.uniform(0.0, min(8.0, 0.5 * (2**attempt))))
                continue
        return ""

    # Port of tongyi_tools.py:Visit.jina_readpage, with the process-local cache
    # (keyed by url) and without the shared cache layer, which was off in the eval.
    @local_cached("jina_readpage", ["url"])
    def jina_readpage(self, url: str) -> str:
        """Read webpage content using the Jina Reader service (cached by URL)."""
        jina_api_key = _env("JINA_API_KEY")
        if not jina_api_key:
            _fatal_credential_error("`JINA_API_KEY` must be set to use the visit tool.")
        headers = {"Authorization": f"Bearer {jina_api_key}"}
        client = self._get_jina_client()

        escalated = False
        escalation_pending = False
        attempt = 0
        # Mutable budget: the one browser-engine escalation grants itself a bonus attempt.
        max_attempts = self.jina_readpage_max_retries
        while attempt < max_attempts:
            escalation_pending = False
            permanent = 0
            challenged = False
            try:
                response = client.get(f"{JINA_READER_URL}{url}", headers=headers)
                if response.status_code == 200:
                    if not response.text:
                        raise LLMToolException(
                            f"Jina returned HTTP 200 with empty body for url={url}"
                        )
                    challenge_sig = _challenge_signature(response.text)
                    if challenge_sig:
                        logger.warning(
                            "[visit] challenge/bot-check page url=%s signature=%r "
                            "escalated=%s body_len=%d",
                            url,
                            challenge_sig,
                            escalated,
                            len(response.text),
                        )
                        # A bot-check page is never page content. Escalate once through Jina's
                        # browser engine, then give up on this URL.
                        if not escalated:
                            escalated = True
                            headers = {
                                **headers,
                                "x-no-cache": "true",
                                "x-engine": "browser",
                            }
                            max_attempts += 1
                            attempt += 1
                            escalation_pending = True
                            continue
                        challenged = True
                    else:
                        return response.text
                elif response.status_code in {401, 402}:
                    _fatal_credential_error(
                        f"Jina API auth/billing failure: HTTP {response.status_code}"
                    )
                elif response.status_code in _PERMANENT_HTTP_STATUSES:
                    permanent = response.status_code
                elif response.status_code == 429:
                    time.sleep(1.0 * (attempt + 1))
                    attempt += 1
                    continue
                else:
                    raise LLMToolException(f"Jina readpage error: HTTP {response.status_code}")
            except APICredentialError:
                raise
            except httpx.InvalidURL as e:
                raise LLMToolException(f"[visit] Invalid URL '{url}': {e}")
            except (LLMToolException, httpx.TimeoutException):
                if attempt == max_attempts - 1:
                    raise LLMToolException("[visit] Failed to read page.")
                time.sleep(0.5)
                attempt += 1
                continue
            if challenged:
                raise LLMToolException(f"[visit] Challenge/bot-check page for url={url}")
            if permanent:
                raise LLMToolException(
                    f"Jina readpage permanent failure: HTTP {permanent} for {url}"
                )
        raise LLMToolException("[visit] Failed to read page.")

    # Port of tongyi_tools.py:Visit.html_readpage_jina.
    def html_readpage_jina(self, url: str) -> str:
        """Read a webpage using Jina with retries."""
        max_attempts = self.html_readpage_max_attempts
        last_error = None
        for attempt in range(max_attempts):
            try:
                content = self.jina_readpage(url)
                if (
                    content
                    and content != "[visit] Empty content."
                    and not content.startswith("[document_parser]")
                ):
                    return content
            except LLMToolException as exc:
                last_error = exc
        detail = f" {last_error}" if last_error else ""
        raise LLMToolException(f"[visit] Failed to read page.{detail}")

    # Port of tongyi_tools.py:Visit._summarize_chunk: the historical ladder
    # (VISIT_SUMMARY_TOKEN_LADDER unset) and the JSON parse retries (SUMMARY_FORCE_JSON unset).
    def _summarize_chunk(self, content: str, goal: str, url: str, max_retries: int) -> dict:
        """One summarizer request, the length-retry ladder, then the JSON parse."""
        summary_page_func = self.call_server
        messages = [
            {
                "role": "user",
                "content": EXTRACTOR_PROMPT.format(webpage_content=content, goal=goal),
            }
        ]
        raw = summary_page_func(messages, max_retries=max_retries)
        # An empty reply usually means the request did not fit the summarizer's window: retry on
        # the first 70% of the characters, three times, then on the first 25,000 characters.
        summary_retries = self.summary_shrink_retries
        while len(raw) < 10 and summary_retries >= 0:
            truncate_length = (
                int(self.summary_shrink_factor * len(content))
                if summary_retries > 0
                else self.summary_fallback_chars
            )
            content = content[:truncate_length]
            extraction_prompt = EXTRACTOR_PROMPT.format(webpage_content=content, goal=goal)
            messages = [{"role": "user", "content": extraction_prompt}]
            raw = summary_page_func(messages, max_retries=max_retries)
            summary_retries -= 1

        parse_retry_times = 0
        while parse_retry_times < self.summary_parse_retries:
            try:
                if isinstance(raw, str):
                    raw = raw.replace("```json", "").replace("```", "").strip()
                raw = json.loads(raw)
                break
            except Exception:
                raw = summary_page_func(messages, max_retries=max_retries)
                parse_retry_times += 1

        if parse_retry_times >= self.summary_parse_retries:
            raise LLMToolException(
                f"[readpage_jina] Failed to parse summary JSON for url={url} "
                f"after {self.summary_parse_retries} retries"
            )
        return raw

    # Port of tongyi_tools.py:Visit.readpage_jina, default configuration only.
    def readpage_jina(self, url: str, goal: str) -> str:
        """Read one page and summarize it for ``goal``. Failures raise LLMToolException."""
        max_retries = self.visit_server_max_retries

        try:
            content = self.html_readpage_jina(url)
        except LLMToolException as e:
            raise LLMToolException(f"[readpage_jina] Page fetch failed for url={url}: {e}") from e

        if (
            content
            and content != "[visit] Empty content."
            and not content.startswith("[document_parser]")
        ):
            chunks = [truncate_to_words(content, SUMMARY_INPUT_MAX_WORDS)]

            parts, last_error = [], None
            for chunk in chunks:
                try:
                    parts.append(self._summarize_chunk(chunk, goal, url, max_retries))
                except LLMToolException as e:
                    last_error = e
            if not parts:
                raise last_error

            useful_information = (
                f"The useful information in {url} for user goal {goal} as follows: \n\n"
                f"Evidence in page: \n"
                f"{_merge_summary_field(parts, 'evidence', 'No evidence available.')}"
                f"\n\n"
                f"Summary: \n"
                f"{_merge_summary_field(parts, 'summary', 'No summary available.')}"
                f"\n\n"
            )

            return useful_information

        raise LLMToolException(f"[readpage_jina] No valid content from url={url}")


# Port of tongyi_tools.py:_merge_summary_field (VISIT_SUMMARY_MERGE unset).
def _merge_summary_field(parts: list, key: str, empty: str) -> str:
    """One field of the summarizer's JSON. A single chunk returns the field as given.

    ``parts[0].get`` raises AttributeError when the reply parsed to JSON that is not an object;
    the caller turns that into the soft-failure text, as the internal tool did.
    """
    if len(parts) == 1:
        return parts[0].get(key, empty)
    values = [v for v in (str(part.get(key, "")).strip() for part in parts) if v]
    return "\n\n".join(values) if values else empty
