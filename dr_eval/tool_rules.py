"""Tool fixes and tool guards of the RL training loop, applied at eval time (Table 2 RL-row setting).

Fixes (env flags, all default off): DR_SEARCH_STRIP_QUOTES, DR_SEARCH_RETRY_UNQUOTED, DR_PYTHON_PREIMPORTS,
DR_PYTHON_EMPTY_OUTPUT_HINT, DR_REFUSAL_LIVELOCK_EXIT. Guards: DR_VISIT_DENY_SEARCH_ENGINES,
DR_VISIT_BOTCHECK_ERROR, DR_TOOL_DEDUP. The eval loop (dr_eval.loop) turns a guard on only when its flag is
explicitly true. Rules: RULES_GYM_RL_V5.
"""

from __future__ import annotations

import ast
import copy
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

logger = logging.getLogger(__name__)

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


class GuardFlag:

    __slots__ = ("attr", "name", "legacy", "default", "counter")

    def __init__(
        self, attr: str, name: str, legacy: Optional[str], default: bool, counter: str
    ) -> None:
        self.attr, self.name, self.legacy, self.default, self.counter = (
            attr,
            name,
            legacy,
            default,
            counter,
        )

    def resolve(self, override: Optional[bool] = None) -> bool:
        if override is not None:
            return bool(override)
        result, source, unparsed = self.default, "the default", []
        for var in (self.name, self.legacy):
            if var is None:
                continue
            raw = os.environ.get(var)
            if raw is None:
                continue
            value = raw.strip().lower()
            if value in _TRUE or value in _FALSE:
                result, source = value in _TRUE, var
                break
            if value:
                unparsed.append((var, raw))
        for var, raw in unparsed:
            logger.warning(
                "%s=%r is not a boolean; ignoring it and using %s from %s", var, raw, result, source
            )
        return result


GUARD_FLAGS = (
    GuardFlag(
        "deny_search_engines",
        "DR_VISIT_DENY_SEARCH_ENGINES",
        None,
        True,
        "visit_search_engine_blocked",
    ),
    GuardFlag(
        "botcheck_error",
        "DR_VISIT_BOTCHECK_ERROR",
        None,
        True,
        "visit_botcheck_pages",
    ),
    GuardFlag("tool_dedup", "DR_TOOL_DEDUP", None, True, "tool_calls_duplicate"),
)
FLAG_NAMES = tuple(f.name for f in GUARD_FLAGS)
LEGACY_FLAG_NAMES = tuple(f.legacy for f in GUARD_FLAGS)


def visit_guards_enabled() -> bool:
    return any(f.resolve() for f in GUARD_FLAGS)


FIX_FLAGS = (
    GuardFlag(
        "search_strip_quotes",
        "DR_SEARCH_STRIP_QUOTES",
        None,
        False,
        "search_queries_unquoted",
    ),
    GuardFlag(
        "search_retry_unquoted",
        "DR_SEARCH_RETRY_UNQUOTED",
        None,
        False,
        "search_retries_unquoted",
    ),
    GuardFlag(
        "python_preimports",
        "DR_PYTHON_PREIMPORTS",
        None,
        False,
        "python_preimports_applied",
    ),
    GuardFlag(
        "python_empty_output_hint",
        "DR_PYTHON_EMPTY_OUTPUT_HINT",
        None,
        False,
        "python_empty_outputs",
    ),
    GuardFlag(
        "refusal_livelock_exit",
        "DR_REFUSAL_LIVELOCK_EXIT",
        None,
        False,
        "refusal_livelock_exits",
    ),
)
FIX_FLAG_NAMES = tuple(f.name for f in FIX_FLAGS)



_SEARCH_ENGINE_RESULTS = (
    ("google", re.compile(r"^(?:[\w-]+\.)*google\.[a-z]{2,3}(?:\.[a-z]{2})?$"), "/search", "q"),
    ("google", re.compile(r"^(?:[\w-]+\.)*google\.[a-z]{2,3}(?:\.[a-z]{2})?$"), "/webhp", "q"),
    ("bing", re.compile(r"^(?:[\w-]+\.)*bing\.com$"), "/search", "q"),
    ("duckduckgo", re.compile(r"^(?:[\w-]+\.)*duckduckgo\.com$"), "/", "q"),
    ("duckduckgo", re.compile(r"^(?:[\w-]+\.)*duckduckgo\.com$"), "/html", "q"),
    ("duckduckgo", re.compile(r"^(?:[\w-]+\.)*duckduckgo\.com$"), "/lite", "q"),
    ("yahoo", re.compile(r"^search\.yahoo\.com$"), "/search", "p"),
    ("yandex", re.compile(r"^(?:[\w-]+\.)*yandex\.[a-z]{2,3}$"), "/search", "text"),
    ("baidu", re.compile(r"^(?:[\w-]+\.)*baidu\.com$"), "/s", "wd"),
    ("ecosia", re.compile(r"^(?:[\w-]+\.)*ecosia\.org$"), "/search", "q"),
    ("brave", re.compile(r"^search\.brave\.com$"), "/search", "q"),
)
VISIT_SECTION_SEPARATOR = "\n=======\n"
_VISIT_HEADER_RE = re.compile(
    r"^The useful information in (?P<url>\S+) for user goal (?P<goal>.*?) as follows:\s*"
    r"(?=Evidence in page:)",
    re.S,
)
_VISIT_HEADER_FALLBACK_RE = re.compile(
    r"^The useful information in (?P<url>\S+) for user goal (?P<goal>.*) as follows:", re.S
)


def visit_header(section: str):
    return _VISIT_HEADER_RE.match(section) or _VISIT_HEADER_FALLBACK_RE.match(section)


_BOTCHECK_SIGNATURES: Dict[str, Tuple[str, ...]] = {
    "unusual traffic from your computer network": (),
    "our systems have detected unusual traffic": (),
    "sending the requests, and not a robot": (),
    "not a robot": ("unusual traffic", "captcha", "recaptcha", "automated", "verify"),
    "sending automated queries": (),
    "enable javascript and cookies to continue": (),
    "checking your browser before accessing": (),
    "verifying you are human": (),
    "verify you are human": (),
    "please verify you are a human": (),
    "attention required! | cloudflare": (),
    "cf-browser-verification": (),
    "please complete the security check": (),
    "access to this page has been denied": (),
    "just a moment": ("javascript", "cloudflare", "cf-", "captcha"),
}
DEDUP_NOTE = (
    "[tool] Duplicate call: this exact {name} call was already made earlier in this session "
    "(call #{k}); its result is repeated below unchanged. Do not repeat it; use a different "
    "query or URL, or answer.\n\n"
)
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>\]\)]+")
_DEDUP_TOOLS = ("search", "visit")


def search_engine_query(url: str) -> Optional[Tuple[str, Optional[str]]]:
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    host = parts.hostname.lower()
    path = parts.path or "/"
    for engine, host_re, prefix, param in _SEARCH_ENGINE_RESULTS:
        if not host_re.match(host):
            continue
        if prefix == "/":
            if path not in ("", "/") or param not in parse_qs(parts.query):
                continue
        elif not (path == prefix or path.startswith(prefix + "/") or path.startswith(prefix + "?")):
            continue
        values = parse_qs(parts.query).get(param)
        query = values[0].strip() if values and values[0] else None
        return engine, query or None
    return None


def visit_urls(args: Dict[str, Any]) -> Tuple[List[str], bool]:
    url = args.get("url")
    if isinstance(url, str):
        s = url.strip()
        if s.startswith("["):
            try:
                loaded = json.loads(s)
            except ValueError:
                loaded = None
            if isinstance(loaded, list):
                return [u for u in loaded if isinstance(u, str)], True
        return [url], False
    if isinstance(url, list):
        return [u for u in url if isinstance(u, str)], True
    return [], False


def search_engine_denial(url: str, goal: Any, engine: str, query: Optional[str]) -> str:
    hint = (
        f" Use the `search` tool with the query instead: {query}"
        if query
        else " Use the `search` tool instead"
    )
    return (
        f"The useful information in {url} for user goal {goal} as follows: \n\n"
        "Evidence in page: \n"
        f"[visit] Search-engine result pages cannot be visited: this URL is a {engine} results "
        f"page, not a source.{hint}.\n\n"
        "Summary: \n"
        "No content was fetched from this URL. Call `search` with the query, then visit one of "
        "the returned result URLs.\n\n"
    )


def botcheck_signature(text: str) -> Optional[str]:
    scan = (text or "").lower()
    for sig, corroborators in _BOTCHECK_SIGNATURES.items():
        if sig in scan and (not corroborators or any(c in scan for c in corroborators)):
            return sig
    return None


def botcheck_replacement(section: str) -> str:
    m = visit_header(section.strip())
    header = (
        f"The useful information in {m.group('url')} for user goal {m.group('goal')} as follows: \n\n"
        if m
        else "The useful information in the visited page as follows: \n\n"
    )
    return (
        header + "Evidence in page: \n"
        "[visit] The page returned a bot-check / anti-automation challenge instead of content; "
        "nothing usable was retrieved. Do not retry this URL; use a different source (another "
        "search result).\n\n"
        "Summary: \n"
        "The webpage could not be accessed (bot-check page).\n\n"
    )


def replace_botcheck_sections(observation: str) -> Tuple[str, int]:
    if not observation:
        return observation, 0
    sections = observation.split(VISIT_SECTION_SEPARATOR)
    replaced = 0
    out = []
    for section in sections:
        m = visit_header(section.strip())
        body = section.strip()[m.end() :] if m else section
        if botcheck_signature(body):
            out.append(botcheck_replacement(section))
            replaced += 1
        else:
            out.append(section)
    if not replaced:
        return observation, 0
    return VISIT_SECTION_SEPARATOR.join(out), replaced


def _norm_text(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.split()).lower()
    if isinstance(value, list):
        return [_norm_text(v) for v in value]
    return value


def dedup_key(tc: Any) -> Optional[str]:
    name = tool_name(tc)
    if name not in _DEDUP_TOOLS:
        return None
    args = tool_arguments(tc)
    if not args:
        return None
    if name == "visit":
        urls, _ = visit_urls(args)
        canon = {"url": sorted(u.strip() for u in urls), "goal": _norm_text(args.get("goal"))}
    else:
        canon = {k: _norm_text(v) for k, v in args.items()}
    return json.dumps({"name": name, "args": canon}, sort_keys=True, ensure_ascii=False)


def urls_in_text(text: str) -> List[str]:
    return [u.rstrip(".,;:") for u in _URL_IN_TEXT_RE.findall(text or "")]




def tool_name(tc: Any) -> Optional[str]:
    if isinstance(tc, dict):
        fn = tc.get("function") or {}
        return fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
    return getattr(getattr(tc, "function", None), "name", None)


def tool_arguments(tc: Any) -> Dict[str, Any]:
    if isinstance(tc, dict):
        fn = tc.get("function") or {}
        args = fn.get("arguments", {}) if isinstance(fn, dict) else getattr(fn, "arguments", {})
    else:
        args = getattr(getattr(tc, "function", None), "arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return {}
    return args if isinstance(args, dict) else {}


def _with_arguments(tc: Any, args: Dict[str, Any]) -> Any:
    encoded = json.dumps(args)
    if isinstance(tc, dict):
        fn = tc.get("function") or {}
        if isinstance(fn, dict):
            return {**tc, "function": {**fn, "arguments": encoded}}
    new = copy.copy(tc)
    new.function = copy.copy(tc.function)
    new.function.arguments = encoded
    return new


def message_content(message: Any) -> Optional[str]:
    if message is None:
        return None
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", None)


def _set_message_content(message: Any, content: Optional[str]) -> None:
    if isinstance(message, dict):
        message["content"] = content
    else:
        message.content = content



_COUNTERS = (
    "visit_search_engine_blocked",
    "visit_botcheck_pages",
    "tool_calls_duplicate",
    "visit_urls_total",
    "visit_urls_unseen",
)


class GuardPlan:

    __slots__ = ("entries", "to_run")

    def __init__(self, entries: List[Tuple[str, Any, str, Optional[str], Any]], to_run: List[Any]):
        self.entries = entries
        self.to_run = to_run


class ToolGuardState:

    def __init__(
        self,
        deny_search_engines: Optional[bool] = None,
        botcheck_error: Optional[bool] = None,
        tool_dedup: Optional[bool] = None,
    ) -> None:
        overrides = {
            "deny_search_engines": deny_search_engines,
            "botcheck_error": botcheck_error,
            "tool_dedup": tool_dedup,
        }
        for flag in GUARD_FLAGS:
            setattr(self, flag.attr, flag.resolve(overrides[flag.attr]))
        self.reset()

    @property
    def enabled(self) -> bool:
        return self.deny_search_engines or self.botcheck_error or self.tool_dedup

    def reset(self) -> None:
        for name in _COUNTERS:
            setattr(self, name, 0)
        self._seen_urls: set = set()
        self._past_calls: Dict[str, Tuple[int, str]] = {}
        self._call_counter = 0
        self._reported: Dict[str, int] = {name: 0 for name in _COUNTERS}

    def _plan_visit(self, tc: Any) -> Tuple[Optional[Any], str]:
        args = tool_arguments(tc)
        urls, was_list = visit_urls(args)
        goal = args.get("goal", "")
        denied: List[str] = []
        kept: List[str] = []
        for u in urls:
            hit = search_engine_query(u) if self.deny_search_engines else None
            if hit is not None:
                denied.append(search_engine_denial(u, goal, hit[0], hit[1]))
            else:
                kept.append(u)
        self.visit_search_engine_blocked += len(denied)
        self.visit_urls_total += len(urls)
        self.visit_urls_unseen += sum(1 for u in kept if u.strip() not in self._seen_urls)
        note = VISIT_SECTION_SEPARATOR.join(denied)
        if not denied:
            return tc, ""
        if not kept:
            return None, note
        new_url: Any = kept if (was_list or len(kept) > 1) else kept[0]
        return _with_arguments(tc, dict(args, url=new_url)), note

    def _remember(self, key: Optional[str], observation: Optional[str]) -> None:
        self._call_counter += 1
        if observation:
            self._seen_urls.update(urls_in_text(observation))
        if key is not None and observation and key not in self._past_calls:
            self._past_calls[key] = (self._call_counter, observation)

    def plan(self, tool_calls: List[Any]) -> GuardPlan:
        entries: List[Tuple[str, Any, str, Optional[str], Any]] = []
        to_run: List[Any] = []
        seen_this_turn: set = set()
        for tc in tool_calls:
            key = dedup_key(tc) if self.tool_dedup else None
            if key is not None and key in self._past_calls:
                k, previous = self._past_calls[key]
                self.tool_calls_duplicate += 1
                note = DEDUP_NOTE.format(name=tool_name(tc), k=k)
                entries.append(("dup", note + previous, "", key, tc))
                continue
            if key is not None and key in seen_this_turn:
                self.tool_calls_duplicate += 1
                entries.append(("dup_turn", tool_name(tc), "", key, tc))
                continue
            if key is not None:
                seen_this_turn.add(key)
            if tool_name(tc) == "visit":
                call, note = self._plan_visit(tc)
                if call is None:
                    entries.append(("skip", note, "", key, tc))
                    continue
                entries.append(("run", len(to_run), note, key, tc))
                to_run.append(call)
                continue
            entries.append(("run", len(to_run), "", key, tc))
            to_run.append(tc)
        return GuardPlan(entries, to_run)

    def merge(self, plan: GuardPlan, results: List[Any], make_message: Any) -> List[Any]:
        contents = [message_content(m) for m in results]
        aligned = len(contents) == len(plan.to_run)
        if not aligned and plan.to_run:
            logger.warning(
                "tool executor returned %d messages for %d calls", len(contents), len(plan.to_run)
            )

        merged: List[Any] = []
        for kind, payload, note, key, tc in plan.entries:
            if kind == "dup":
                merged.append(make_message(tc, payload))
                continue
            if kind == "dup_turn":
                entry = self._past_calls.get(key)
                replay = DEDUP_NOTE.format(name=payload, k=entry[0]) + entry[1] if entry else None
                merged.append(make_message(tc, replay))
                continue
            if kind == "skip":
                merged.append(make_message(tc, payload))
                self._remember(key, payload)
                continue
            idx = payload
            usable = aligned and idx < len(contents)
            content = contents[idx] if usable else None
            if content and self.botcheck_error and tool_name(plan.to_run[idx]) == "visit":
                content, n_bot = replace_botcheck_sections(content)
                self.visit_botcheck_pages += n_bot
            if note and content:
                content = note + VISIT_SECTION_SEPARATOR + content
            elif note and not content:
                content = note
            if usable:
                message = results[idx]
                if content != contents[idx]:
                    _set_message_content(message, content)
                merged.append(message)
            else:
                merged.append(make_message(tc, content))
            self._remember(key, content)
        return merged

    def metrics(self) -> Dict[str, float]:
        if not self.enabled:
            return {}
        return {name: float(getattr(self, name)) for name in _COUNTERS}

    def drain_counters(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for name in _COUNTERS:
            value = getattr(self, name)
            delta = value - self._reported[name]
            if delta:
                out[name] = delta
                self._reported[name] = value
        return out



SEARCH_TOOLS = ("search", "web_search")
SEARCH_QUERY_KEYS = ("query", "query_list")
PYTHON_TOOL = "python_interpreter"

PYTHON_PREIMPORT_HEADER = (
    "import math, itertools, re, json, collections, fractions, statistics\n"
    "try:\n    import numpy as np\nexcept ImportError:\n    pass\n"
    "try:\n    import sympy as sp\nexcept ImportError:\n    pass\n"
)
EMPTY_OUTPUT_HINT = (
    "\n[python] The code ran but printed nothing. Use print() for any value you want to see."
)
_STRIP_QUOTES_RE = re.compile(r'\\?["“”]|(?<!\w)\\?[\'‘’]|\\?[\'‘’](?!\w)')
_FIX_COUNTERS = (
    "search_queries_unquoted",
    "search_retries_unquoted",
    "python_preimports_applied",
    "python_empty_outputs",
)
_ZERO_RESULTS_RE = re.compile(r"found 0 results|No results found")
_RESULT_COUNT_RE = re.compile(r"found (\d+) results")
_NO_RESULTS_RE = re.compile(r"No results found")
_QUOTE_CHARS = "\"\u201c\u201d\u2018\u2019'"
SERVICE_ERROR_PREFIXES = (
    "[search] Temporary service error:",
    "[visit] Temporary service error:",
)
_RAW_FAILURE_PREFIXES = ("Error: Tool ", "ToolTimeoutError: ")
SEARCH_RETRY_NOTE = (
    "[search] The quoted (exact-phrase) query returned 0 results; the results below are for the same "
    "query without quotes.\n\n"
)
RULES_TONGYI_RL_0930 = "tongyi-rl-0930"
RULES_GYM_RL_V5 = "gym-rl-v5"
FIX_RULES = (RULES_TONGYI_RL_0930, RULES_GYM_RL_V5)


def search_drew_nothing(content: str) -> bool:
    counts = _RESULT_COUNT_RE.findall(content)
    if counts:
        return all(c == "0" for c in counts)
    return bool(_NO_RESULTS_RE.search(content))


def retry_failed(content: Any, is_error: bool = False) -> bool:
    return (
        not content
        or bool(is_error)
        or (
            isinstance(content, str)
            and content.startswith(SERVICE_ERROR_PREFIXES + _RAW_FAILURE_PREFIXES)
        )
    )


def query_texts(query: Any) -> Any:
    if isinstance(query, str) and query.lstrip().startswith("["):
        loaded: Any = None
        try:
            loaded = json.loads(query)
        except ValueError:
            try:
                loaded = ast.literal_eval(query.strip())
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                return query
        if isinstance(loaded, list):
            return loaded
    return query


def strip_query_quotes(query: Any) -> Any:

    def one(q: Any) -> Any:
        if not isinstance(q, str):
            return q
        out = " ".join(_STRIP_QUOTES_RE.sub("", q).split())
        return out if out else q

    if isinstance(query, str):
        return one(query)
    if isinstance(query, list):
        return [one(q) for q in query]
    return query


def strip_search_quotes(calls: List[Any], decode_lists: bool = False) -> Tuple[List[Any], int]:
    out: List[Any] = []
    changed = 0
    for tc in calls:
        if tool_name(tc) not in SEARCH_TOOLS:
            out.append(tc)
            continue
        args = tool_arguments(tc)
        key = next((k for k in SEARCH_QUERY_KEYS if k in args), None)
        if key is None:
            out.append(tc)
            continue
        query = query_texts(args[key]) if decode_lists else args[key]
        new_query = strip_query_quotes(query)
        if new_query == query:
            out.append(tc)
            continue
        if isinstance(query, list):
            changed += sum(1 for a, b in zip(query, new_query) if a != b)
        else:
            changed += 1
        out.append(_with_arguments(tc, dict(args, **{key: new_query})))
    return out, changed


_PRINT_VALUE = (
    "__cell_value = (\n{code}\n)\nif __cell_value is not None:\n    print(__cell_value)\n"
)


def _future_block_end(body: List[ast.stmt]) -> int:
    end = 0
    for i, node in enumerate(body):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            end = node.end_lineno or node.lineno
        elif not (
            i == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            break
    return end


def with_preimports(code: str) -> str:
    try:
        expression = ast.parse(code, mode="eval").body
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        expression = None
    printing = (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Name)
        and expression.func.id == "print"
    )
    if expression is not None and not printing:
        return PYTHON_PREIMPORT_HEADER + _PRINT_VALUE.format(code=code)
    try:
        end = _future_block_end(ast.parse(code).body)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        end = 0
    if not end:
        return PYTHON_PREIMPORT_HEADER + code
    lines = code.splitlines(keepends=True)
    head = "".join(lines[:end])
    return (
        head
        + ("" if head.endswith("\n") else "\n")
        + PYTHON_PREIMPORT_HEADER
        + "".join(lines[end:])
    )


def apply_python_preimports(calls: List[Any], placed: bool = False) -> Tuple[List[Any], int]:
    out: List[Any] = []
    applied = 0
    for tc in calls:
        if tool_name(tc) != PYTHON_TOOL:
            out.append(tc)
            continue
        args = tool_arguments(tc)
        code = args.get("code")
        if not isinstance(code, str) or (
            PYTHON_PREIMPORT_HEADER in code if placed else code.startswith(PYTHON_PREIMPORT_HEADER)
        ):
            out.append(tc)
            continue
        applied += 1
        new_code = with_preimports(code) if placed else PYTHON_PREIMPORT_HEADER + code
        out.append(_with_arguments(tc, dict(args, code=new_code)))
    return out, applied


def with_empty_output_hint(content: Any) -> Tuple[Any, bool]:
    if not isinstance(content, str) or '"stdout"' not in content:
        return content, False
    try:
        body = json.loads(content)
    except ValueError:
        return content, False
    if not isinstance(body, dict) or set(body) != {"stdout", "stderr"}:
        return content, False
    if str(body.get("stdout") or "").strip() or str(body.get("stderr") or "").strip():
        return content, False
    return content + EMPTY_OUTPUT_HINT, True


def _with_content(message: Any, content: Optional[str]) -> Any:
    if isinstance(message, dict):
        return {**message, "content": content}
    new = copy.copy(message)
    new.content = content
    return new


class ToolFixState:

    SEARCH_RETRY_NOTE = SEARCH_RETRY_NOTE

    def __init__(
        self,
        search_strip_quotes: Optional[bool] = None,
        search_retry_unquoted: Optional[bool] = None,
        python_preimports: Optional[bool] = None,
        python_empty_output_hint: Optional[bool] = None,
        refusal_livelock_exit: Optional[bool] = None,
        rules: str = RULES_TONGYI_RL_0930,
    ) -> None:
        if rules not in FIX_RULES:
            raise ValueError(f"tool fix rules {rules!r} are not one of {FIX_RULES}")
        self.rules = rules
        overrides = {
            "search_strip_quotes": search_strip_quotes,
            "search_retry_unquoted": search_retry_unquoted,
            "python_preimports": python_preimports,
            "python_empty_output_hint": python_empty_output_hint,
            "refusal_livelock_exit": refusal_livelock_exit,
        }
        for flag in FIX_FLAGS:
            setattr(self, flag.attr, flag.resolve(overrides[flag.attr]))
        self.reset()

    def reset(self) -> None:
        for name in _FIX_COUNTERS:
            setattr(self, name, 0)
        self._reported: Dict[str, int] = {name: 0 for name in _FIX_COUNTERS}

    @property
    def enabled(self) -> bool:
        return bool(
            self.search_strip_quotes
            or self.python_preimports
            or self.python_empty_output_hint
            or self.search_retry_unquoted
        )

    def retry_arguments(
        self, name: Optional[str], arguments: Dict[str, Any], content: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        if not self.search_retry_unquoted or name not in SEARCH_TOOLS:
            return None
        v5 = self.rules == RULES_GYM_RL_V5
        if not isinstance(content, str) or not (
            search_drew_nothing(content) if v5 else _ZERO_RESULTS_RE.search(content)
        ):
            return None
        key = next((k for k in SEARCH_QUERY_KEYS if k in arguments), None)
        if key is None:
            return None
        query = query_texts(arguments[key]) if v5 else arguments[key]
        texts = [query] if isinstance(query, str) else query if isinstance(query, list) else []
        if not any(isinstance(q, str) and any(c in q for c in _QUOTE_CHARS) for q in texts):
            return None
        stripped = strip_query_quotes(query)
        if stripped == query:
            return None
        self.search_retries_unquoted += 1
        return dict(arguments, **{key: stripped})

    def rewrite(self, calls: List[Any]) -> List[Any]:
        out = list(calls)
        v5 = self.rules == RULES_GYM_RL_V5
        if self.search_strip_quotes:
            out, n = strip_search_quotes(out, decode_lists=v5)
            self.search_queries_unquoted += n
        if self.python_preimports:
            out, n = apply_python_preimports(out, placed=v5)
            self.python_preimports_applied += n
        return out

    def retry_calls(self, calls: List[Any], results: List[Any]) -> List[Tuple[int, Any]]:
        out: List[Tuple[int, Any]] = []
        v5 = self.rules == RULES_GYM_RL_V5
        for i, (tc, result) in enumerate(zip(calls, results)):
            content = message_content(result)
            if (
                v5
                and _is_error(result)
                and not (isinstance(content, str) and _NO_RESULTS_RE.search(content))
            ):
                continue
            again = self.retry_arguments(tool_name(tc), tool_arguments(tc), content)
            if again is not None:
                out.append((i, _with_arguments(tc, again)))
        return out

    def retried(self, original: Any, retry: Any) -> Any:
        if retry is None or retry_failed(message_content(retry), _is_error(retry)):
            return original
        shown = _with_content(original, SEARCH_RETRY_NOTE + message_content(retry))
        if isinstance(shown, dict):
            if "is_error" in shown:
                shown["is_error"] = False
        elif hasattr(shown, "is_error"):
            shown.is_error = False
        return shown

    def merge_retries(
        self, results: List[Any], retries: List[Tuple[int, Any]], retried: List[Any]
    ) -> List[Any]:
        out = list(results)
        for (i, _), message in zip(retries, retried):
            if self.rules == RULES_GYM_RL_V5:
                out[i] = self.retried(out[i], message)
                continue
            content = message_content(message)
            if content:
                out[i] = _with_content(message, SEARCH_RETRY_NOTE + content)
        return out

    def observe(self, calls: List[Any], results: List[Any]) -> List[Any]:
        if not self.python_empty_output_hint:
            return list(results)
        out: List[Any] = []
        for tc, result in zip(calls, results):
            if tool_name(tc) == PYTHON_TOOL and not _is_error(result):
                content, hit = with_empty_output_hint(message_content(result))
                if hit:
                    self.python_empty_outputs += 1
                    result = _with_content(result, content)
            out.append(result)
        out.extend(results[len(out) :])
        return out

    def metrics(self) -> Dict[str, float]:
        if not self.enabled:
            return {}
        return {name: float(getattr(self, name)) for name in _FIX_COUNTERS}

    def drain_counters(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for name in _FIX_COUNTERS:
            value = getattr(self, name)
            delta = value - self._reported[name]
            if delta:
                out[name] = delta
                self._reported[name] = value
        return out


def _is_error(message: Any) -> bool:
    if isinstance(message, dict):
        return bool(message.get("is_error"))
    return bool(getattr(message, "is_error", False))
