"""One judge request through the litellm Python library.

Two ways to reach a judge:

* direct (default): litellm routes the judge id to its provider. `openai/...` reads
  OPENAI_API_KEY and `gemini/...` reads GEMINI_API_KEY.
* an OpenAI-compatible endpoint (for example a LiteLLM proxy): pass `api_base` and `api_key`.
  The judge id is then sent unchanged as the request's `model` (litellm's `openai/` prefix
  selects the OpenAI wire format and is removed before the request goes out).

Retries follow the internal grader: the client retries a failed request
(DR_GRADE_JUDGE_RETRIES, default 5) with a per-request timeout (DR_GRADE_JUDGE_TIMEOUT, default
300 s), and a rate-limit, timeout or connection error is tried again up to 5 times with a
2 s wait that doubles up to 60 s. grade.py adds the row-level retry passes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
from typing import Any, Awaitable, Callable, Dict, Optional

logger = logging.getLogger(__name__)


# Port of the original harness's _num_env.
def _num_env(name: str, default, cast=int, positive: bool = True):
    """Read a numeric env var, falling back to `default` on unset/blank/garbage."""
    raw = (os.environ.get(name) or "").strip()
    try:
        val = cast(raw)
    except (TypeError, ValueError):
        return default
    if positive and val <= 0:
        return default
    return val


@dataclasses.dataclass(frozen=True)
class JudgeEndpoint:
    """Where judge requests go. Both None: litellm's direct provider routing."""

    api_base: Optional[str] = None
    api_key: Optional[str] = None


@dataclasses.dataclass
class JudgeReply:
    """The reply text (None when the provider returned no content) and the token usage."""

    content: Optional[str]
    usage: Dict[str, int]


class JudgeCredentialError(RuntimeError):
    """The judge rejected the credentials. Every request would fail, so grading stops."""


def litellm_call_args(request: Dict[str, Any], endpoint: JudgeEndpoint) -> Dict[str, Any]:
    """The keyword arguments for litellm.acompletion: the request body plus routing.

    `request` is {"model", "messages", ["response_format"], [sampling]} as
    grade.build_judge_request returns it. Nothing else is added to the body.
    """
    args = dict(request)
    if endpoint.api_base:
        # `openai/<judge id>`: the OpenAI wire format, and the judge id (with its own provider
        # prefix) is the `model` the endpoint receives, as the internal grader sent it.
        args["model"] = "openai/" + request["model"]
        args["api_base"] = endpoint.api_base
        args["api_key"] = endpoint.api_key
    args["timeout"] = _num_env("DR_GRADE_JUDGE_TIMEOUT", 300.0, cast=float)
    args["num_retries"] = _num_env("DR_GRADE_JUDGE_RETRIES", 5)
    return args


async def default_acompletion(**kwargs):
    import litellm

    return await litellm.acompletion(**kwargs)


async def ajudge(
    request: Dict[str, Any],
    endpoint: JudgeEndpoint,
    acompletion: Optional[Callable[..., Awaitable[Any]]] = None,
) -> JudgeReply:
    """Send one judge request. Raises on failure (grade.py records it as a judge error),
    and raises JudgeCredentialError when the credentials are rejected."""
    import litellm

    acompletion = acompletion or default_acompletion
    args = litellm_call_args(request, endpoint)
    # Retries: litellm's num_retries only (DR_GRADE_JUDGE_RETRIES), as the internal grader relied on its API
    # client's max_retries alone; grade.py then makes up to 3 passes over the rows that still failed.
    try:
        response = await acompletion(**args)
    except litellm.AuthenticationError as exc:
        raise JudgeCredentialError(f"judge {request['model']!r}: {type(exc).__name__}") from exc
    content = response.choices[0].message.content
    usage = getattr(response, "usage", None)
    return JudgeReply(
        content=content,
        usage={
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        },
    )
