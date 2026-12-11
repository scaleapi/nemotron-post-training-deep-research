"""Trajectory markers and the judged-text cut (ports of the original harness and trajectory_metrics.py).

Markers are system-role messages appended AFTER the last model call, so the model never sees them. They
record the exit reason, the system prompt digest, the tool-call policy, the protocol and the attempt count.
`gym_judged_text` is the text the judge reads and the empty-answer re-run keys on.
"""
import hashlib
import re
from typing import Any, Dict, List, Optional


def extract_user_question(messages: List[Dict[str, Any]]) -> str:
    for message in messages:
        if message["role"] == "user":
            return message["content"]
    raise ValueError("No user question found in messages")


def _maybe_model_dump(message: Any) -> Dict[str, Any]:
    if hasattr(message, "model_dump"):
        return message.model_dump()
    return message


EXHAUSTION_EXIT_NONE = "none"


EXHAUSTION_EXIT_CONTEXT_OVERFLOW = "context_overflow"


EXHAUSTION_EXIT_EMPTY_RESPONSE = "empty_response"


EXHAUSTION_EXIT_TIME_LIMIT = "time_limit"


EXHAUSTION_EXIT_TOKEN_BUDGET = "token_budget"


EXHAUSTION_EXIT_TURN_CAP = "turn_cap"


EXHAUSTION_EXIT_REFUSAL_LIVELOCK = "refusal_livelock"


EXHAUSTION_EXITS = (
    EXHAUSTION_EXIT_NONE,
    EXHAUSTION_EXIT_CONTEXT_OVERFLOW,
    EXHAUSTION_EXIT_EMPTY_RESPONSE,
    EXHAUSTION_EXIT_TIME_LIMIT,
    EXHAUSTION_EXIT_TOKEN_BUDGET,
    EXHAUSTION_EXIT_TURN_CAP,
    EXHAUSTION_EXIT_REFUSAL_LIVELOCK,
)


_EXHAUSTION_MARKER_RE = re.compile(r"<exhaustion_exit>\s*([a-z_]+)\s*</exhaustion_exit>")


def exhaustion_marker(exit_reason: str) -> Dict[str, str]:
    if exit_reason not in EXHAUSTION_EXITS:
        raise ValueError(
            f"unknown exhaustion exit {exit_reason!r}; known exits are {EXHAUSTION_EXITS}"
        )
    return {"role": "system", "content": f"<exhaustion_exit>{exit_reason}</exhaustion_exit>"}


def is_exhaustion_marker(message: Any) -> bool:
    msg = _maybe_model_dump(message)
    if not isinstance(msg, dict) or msg.get("role") != "system":
        return False
    return bool(_EXHAUSTION_MARKER_RE.fullmatch(str(msg.get("content") or "").strip()))


_SYSTEM_PROMPT_DIGEST_CHARS = 12


_PROMPT_ID_RE = re.compile(r"[A-Za-z0-9_.-]+")


def system_prompt_digest(prompt_text: str) -> str:
    encoded = (prompt_text or "").encode("utf-8", "replace")
    return hashlib.sha256(encoded).hexdigest()[:_SYSTEM_PROMPT_DIGEST_CHARS]


def system_prompt_marker(prompt_id: str, prompt_text: str) -> Dict[str, str]:
    if not _PROMPT_ID_RE.fullmatch(prompt_id or ""):
        raise ValueError(
            f"prompt_id {prompt_id!r} is not readable back by _SYSTEM_PROMPT_MARKER_RE; "
            "use letters, digits, dot, dash or underscore"
        )
    digest = system_prompt_digest(prompt_text)
    chars = len(prompt_text or "")
    return {
        "role": "system",
        "content": f"<system_prompt>{prompt_id} sha256:{digest} {chars} chars</system_prompt>",
    }


_TOOL_CALL_POLICIES = frozenset(
    {"reject_turn", "execute_all", "first_only", "mixed", "undetermined"}
)


def effective_tool_parser(tool_parser: Optional[str], use_qwen35: bool = False) -> str:
    if tool_parser and tool_parser != "auto":
        return tool_parser
    return "qwen35" if use_qwen35 else "hermes"


def tool_call_policy_marker(
    tool_parser: Optional[str],
    max_tool_calls: Optional[int],
    policy: str,
    use_qwen35: bool = False,
) -> Dict[str, str]:
    if policy not in _TOOL_CALL_POLICIES:
        raise ValueError(
            f"policy {policy!r} is not one of {sorted(_TOOL_CALL_POLICIES)}; "
            "a new policy has to be added here so readers can compare arms on it"
        )
    parser = effective_tool_parser(tool_parser, use_qwen35)
    if not _PROMPT_ID_RE.fullmatch(parser):
        raise ValueError(f"tool_parser {parser!r} is not readable back by _TOOL_CALL_MARKER_RE")
    if max_tool_calls is None:
        cap = "none"
    else:
        if int(max_tool_calls) < 1:
            raise ValueError(
                f"max_tool_calls={max_tool_calls!r} would refuse every turn; "
                "pass None for uncapped"
            )
        cap = str(int(max_tool_calls))
    return {
        "role": "system",
        "content": f"<tool_calls>parser:{parser} cap:{cap} policy:{policy}</tool_calls>",
    }


def protocol_marker(protocol_name: str) -> Dict[str, str]:
    if not _PROMPT_ID_RE.fullmatch(protocol_name or ""):
        raise ValueError(
            f"protocol name {protocol_name!r} is not readable back by _PROTOCOL_MARKER_RE"
        )
    return {"role": "system", "content": f"<protocol>{protocol_name}</protocol>"}


_GYM_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


_GYM_CALL_MARKUP_RES = (
    re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL),
    re.compile(r"<function=.*?</function>", re.DOTALL),
)


def gym_message_text(content: Optional[str]) -> str:
    text = _GYM_THINK_RE.sub("", content or "")
    for pat in _GYM_CALL_MARKUP_RES:
        text = pat.sub("", text)
    return text.strip()


def gym_bare_close(content: Optional[str]) -> bool:
    return "</think>" in _GYM_THINK_RE.sub("", content or "")


def gym_reasoning_cut(text: Optional[str], *, think_scaffold: Optional[bool] = None) -> str:
    raw = text or ""
    t = _GYM_THINK_RE.sub("", raw)
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    elif think_scaffold and not _GYM_THINK_RE.search(raw):
        t = ""
    return t.strip()


def gym_visible_text(content: Optional[str], *, think_scaffold: Optional[bool] = None) -> str:
    outside_calls = content or ""
    for pat in _GYM_CALL_MARKUP_RES:
        outside_calls = pat.sub("", outside_calls)
    closed = bool(_GYM_THINK_RE.search(outside_calls))
    return gym_reasoning_cut(
        gym_message_text(content), think_scaffold=think_scaffold and not closed
    )


def gym_judged_text(messages: List[Any], *, think_scaffold: Optional[bool] = None) -> str:
    turns: List[Any] = []
    for message in messages or []:
        msg = _maybe_model_dump(message)
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            turns.append(msg.get("content"))
    scaffold = bool(think_scaffold) and any(gym_bare_close(c) for c in turns if isinstance(c, str))
    for content in reversed(turns):
        text = gym_visible_text(content, think_scaffold=scaffold)
        if text:
            return text
    return ""


def gym_attempts_marker(attempts: int) -> Dict[str, str]:
    if int(attempts) < 1:
        raise ValueError(f"gym_attempts must be >= 1, got {attempts}")
    return {"role": "system", "content": f"<gym_attempts>{int(attempts)}</gym_attempts>"}


THINK_SCAFFOLD_PARSERS = ("hermes", "qwen35_xml", "qwen35", "qwen3_coder")


NO_THINK_SCAFFOLD_PARSERS = ("atem", "harmony", "openai")


def think_scaffold_for_parser(tool_parser: Optional[str]) -> Optional[bool]:
    if not tool_parser:
        return None
    p = str(tool_parser).strip().lower()
    if p in THINK_SCAFFOLD_PARSERS:
        return True
    if p in NO_THINK_SCAFFOLD_PARSERS:
        return False
    return None
