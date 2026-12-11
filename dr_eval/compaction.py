"""NeMo Gym's context reset (port of the original harness, the gym_reset path only).

When the prompt passes the token limit, the history is cut to the last N tool rounds. A round is one assistant
turn followed by its tool results; each kept assistant turn is reduced to its call markup. The system turn and
the question stay in front (the loop keeps them apart from the body this module cuts).
"""
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class CompactionConfig:
    type: str = "discard_all"
    max_compactions: int = 4
    token_limit: Optional[int] = None

    @classmethod
    def from_obj(cls, obj) -> Optional["CompactionConfig"]:
        if not obj:
            return None
        if isinstance(obj, CompactionConfig):
            return obj

        unknown = set(obj) - {"type", "max_compactions", "token_limit"}
        if unknown:
            raise ValueError(
                f"compaction: unknown key(s) {sorted(unknown)}; "
                f"expected any of ['type', 'max_compactions', 'token_limit']"
            )

        ctype = str(obj.get("type", "discard_all"))
        if ctype != "summary" and ctype != "discard_all":
            if ctype.startswith("keep_last_"):
                num = ctype.split("keep_last_", 1)[1]
            elif ctype.startswith(GYM_RESET_PREFIX):
                num = ctype.split(GYM_RESET_PREFIX, 1)[1]
            elif ctype.startswith(GYM_FOLD_PREFIX):
                num = ctype.split(GYM_FOLD_PREFIX, 1)[1]
            else:
                num = ctype.split("_", 1)[1] if ctype.startswith("discard_") else None
            if num is None or not num.isdigit():
                raise ValueError(
                    f"compaction.type={ctype!r} is not a supported strategy; "
                    f"expected 'summary', 'discard_all', 'discard_<int>' (e.g. discard_75), "
                    f"'keep_last_<int>' (e.g. keep_last_5), 'gym_reset_<int>' (e.g. gym_reset_3) or "
                    f"'gym_fold_<int>' (e.g. gym_fold_8)"
                )

        return cls(
            type=ctype,
            max_compactions=int(obj.get("max_compactions", 4)),
            token_limit=int(obj["token_limit"]) if obj.get("token_limit") else None,
        )


def _msg_content(m) -> str:
    if isinstance(m, dict):
        return m.get("content", "") or ""
    return getattr(m, "content", "") or ""


def _msg_role(m):
    if isinstance(m, dict):
        return m.get("role")
    return getattr(m, "role", None)


def _msg_name(m):
    if isinstance(m, dict):
        return m.get("name")
    return getattr(m, "name", None)


def _is_bare_tool_result(m) -> bool:
    return (
        _msg_role(m) == "user" and bool(_msg_name(m)) and "<tool_response>" not in _msg_content(m)
    )


def _is_tool_result(m) -> bool:
    return (
        _msg_role(m) == "user" and "<tool_response>" in _msg_content(m)
    ) or _is_bare_tool_result(m)


GYM_RESET_PREFIX = "gym_reset_"


_GYM_TOOL_CALL_SPAN_RE = re.compile(r"<tool_call>.*</tool_call>", re.DOTALL)


_GYM_FUNCTION_SPAN_RE = re.compile(r"<function=.*</function>", re.DOTALL)


def gym_reset_rounds(ctype: str) -> Optional[int]:
    if not ctype.startswith(GYM_RESET_PREFIX):
        return None
    try:
        return max(0, int(ctype.split(GYM_RESET_PREFIX, 1)[1]))
    except ValueError:
        return None


def _only_tool_call_markup(content: str) -> str:
    text = content or ""
    m = _GYM_TOOL_CALL_SPAN_RE.search(text) or _GYM_FUNCTION_SPAN_RE.search(text)
    return m.group(0) if m else text


def gym_reset(body: list, n: int) -> list:
    if n <= 0:
        return []
    rounds = []
    i = len(body) - 1
    while i >= 0 and len(rounds) < n:
        if _is_tool_result(body[i]):
            results = []
            while i >= 0 and _is_tool_result(body[i]):
                results.insert(0, body[i])
                i -= 1
            if i >= 0 and _msg_role(body[i]) == "assistant":
                call = body[i]
                base = call if isinstance(call, dict) else {"role": "assistant"}
                call_only = {
                    **base,
                    "role": "assistant",
                    "content": _only_tool_call_markup(_msg_content(call)),
                }
                rounds.insert(0, [call_only] + results)
                i -= 1
        else:
            i -= 1
    out: list = []
    for r in rounds:
        out.extend(r)
    return out


GYM_FOLD_PREFIX = "gym_fold_"


def gym_fold_rounds(ctype: str) -> Optional[int]:
    if not ctype.startswith(GYM_FOLD_PREFIX):
        return None
    try:
        return max(0, int(ctype.split(GYM_FOLD_PREFIX, 1)[1]))
    except ValueError:
        return None


def gym_reset_is_noop(body: list, new_body: list) -> bool:
    if len(body) != len(new_body):
        return False
    return all(
        _msg_role(a) == _msg_role(b) and (_msg_content(a) or "") == (_msg_content(b) or "")
        for a, b in zip(body, new_body)
    )
