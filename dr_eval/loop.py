"""The agent loop: NVIDIA NeMo Gym's BrowseComp loop rules with Serper / Jina / Python tools
(port of the original harness, the setting of the paper's Table 2 RL row).

Rules, per rollout:
1. Up to 3 whole attempts while the last assistant message has no text after its reasoning.
2. Each step: if the prompt is over the reset limit, cut the history to the last N tool rounds (the step is
   spent). Else sample one turn (temperature, top_p, max_tokens from the caller).
3. A turn with no tool call is the final answer. A turn that is reasoning only spends a step and is resampled.
   A turn cut at max_tokens ends the rollout.
4. Every call of a turn runs, with the training tool fixes and guards when their DR_ flags are set. Each result
   goes back as a user `<tool_response>` turn with "[N turns remaining out of 400]", and a SYSTEM NOTE at steps
   100, 200 and 350.
5. With feed_reasoning_back, the model's past reasoning stays in the prompt.

The returned trajectory is append-only: every model turn, every tool result, reset notes and closing markers.
"""
import asyncio
import contextlib
import contextvars
import copy
import logging
import os
import re
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import openai
from openai.types.chat import ChatCompletionMessageToolCall

from . import tool_rules as tool_guards
from . import protocol as protocols
from .compaction import (
    CompactionConfig,
    gym_fold_rounds,
    gym_reset,
    gym_reset_is_noop,
    gym_reset_rounds,
)
from .markers import (
    EXHAUSTION_EXIT_CONTEXT_OVERFLOW,
    EXHAUSTION_EXIT_NONE,
    EXHAUSTION_EXIT_TOKEN_BUDGET,
    EXHAUSTION_EXIT_TURN_CAP,
    exhaustion_marker,
    extract_user_question,
    gym_attempts_marker,
    gym_bare_close,
    gym_judged_text,
    gym_reasoning_cut,
    is_exhaustion_marker,
    protocol_marker,
    system_prompt_marker,
    think_scaffold_for_parser,
    tool_call_policy_marker,
)
from .messages import (
    ChatCompletionMessage,
    ToolMessage,
    cast_to_oai_messages,
    get_json_schema,
    tool_acompletion,
)
from .parsing import _parse_tool_call_json, extract_tool_call_strs
from .tokens import count_tokens_with_tokenizer, get_served_tokenizer

logger = logging.getLogger(__name__)

# Policy-call retries (port of the original agent loop): 3 attempts, 1 s then 2 s back-off, transient errors only.
_POLICY_RETRY_ATTEMPTS = 3
_POLICY_RETRY_BASE_DELAY_S = 1.0
_RETRYABLE_POLICY_ERRORS = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


def _finish_reason(response) -> Optional[str]:
    try:
        return getattr(response.choices[0], "finish_reason", None)
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


class _NullTimer:
    """Per-turn timing hooks of the internal harness (diagnostic only; no effect on the rollout)."""

    def record_turn(self, **_kw) -> None:
        pass

    def flush(self, **_kw) -> None:
        pass


class _Watch:
    seconds = 0.0


@contextlib.contextmanager
def _stopwatch():
    w = _Watch()
    t0 = time.monotonic()
    try:
        yield w
    finally:
        w.seconds = time.monotonic() - t0


@contextlib.contextmanager
def gym_workspace():
    """Gym's per-rollout workspace for its own file tools. Unused by these tools: a no-op."""
    yield None


def _resolve_protocol(arg) -> "protocols.Protocol":
    if arg is None or arg == protocols.NEMO_GYM_OURTOOLS.name:
        return protocols.NEMO_GYM_OURTOOLS
    if isinstance(arg, protocols.Protocol):
        return arg
    raise ValueError(f"unknown protocol {arg!r}; this harness runs {protocols.NEMO_GYM_OURTOOLS.name!r}")


def _parse_prompt_date(value) -> Optional[datetime]:
    """`prompt_date` kwarg ("YYYY-MM-DD") to pin the date in the system prompt; None = today."""
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value
    return datetime.strptime(str(value), "%Y-%m-%d")


# The kept attempt's tool-fix and guard counters, for the runner to write on the row.
ROW_TOOL_COUNTERS: contextvars.ContextVar = contextvars.ContextVar("dr_eval_row_tool_counters", default=None)


def _record_tool_fix_counts(counts: Dict[str, float]) -> None:
    if not counts:
        return
    logger.info("[gym] tool fixes / guards on this row: %s", {k: int(v) for k, v in counts.items()})
    sink = ROW_TOOL_COUNTERS.get()
    if sink is not None:
        sink.update({k: int(v) for k, v in counts.items()})


GYM_LOOP_RULES = "nemo_gym"


GYM_EMPTY_ANSWER_ATTEMPTS = 3


_GYM_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _content_without_reasoning(content: Any) -> Any:
    if not isinstance(content, str):
        return content
    text = _GYM_THINK_BLOCK_RE.sub("", content)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.lstrip("\n") if text.strip() else ""


_OTHER_LOOP_KNOBS = (
    "strict_generation",
    "break_on_truncation",
    "post_think_answer",
    "terminate_at_answer",
    "fix_verification_selfloop",
    "force_answer_at_exhaustion",
    "max_static_refusals",
    "max_tool_calls",
)


_UNSUPPORTED_TOOL_PARSERS = ("harmony", "atem", "muse_glimmer")


def gym_turns_remaining_suffix(step: int, max_steps: int) -> str:
    return "\n\n[%d turns remaining out of %d]" % (max_steps - step, max_steps)


def gym_system_note(step: int, max_steps: int) -> Optional[str]:
    quarter = max_steps // 4
    half = max_steps // 2
    near_end = int(max_steps * 0.875)
    if step == quarter:
        return (
            "\n\n\n\n\n"
            "[SYSTEM NOTE: You have used %d out of %d turns. "
            "Please consider consolidating your findings and "
            "delivering an answer soon.]" % (step, max_steps)
        )
    if step == half:
        return (
            "\n\n\n\n\n"
            "[SYSTEM NOTE: You have used %d out of %d turns — "
            "you are halfway through your budget. You should start "
            "formulating your final answer based on the research "
            "you have already done. Do not keep searching endlessly.]" % (step, max_steps)
        )
    if step == near_end:
        return (
            "\n\n\n\n\n"
            "[SYSTEM NOTE: URGENT — You have used %d out of %d turns. "
            "You are almost out of turns. YOU MUST deliver your final "
            "answer NOW using the information you have already gathered. "
            "Do NOT make any more tool calls. Provide your best answer "
            "immediately in the required format with 'Exact Answer:' on "
            "a line by itself.]" % (step, max_steps)
        )
    return None


def _parse_gym(
    text: str,
    tool_names: set,
    parsed_tool_calls: Optional[List[ChatCompletionMessageToolCall]],
    use_qwen35: bool,
    tool_parser: Optional[str],
    tool_output_suffix: str = "",
) -> Tuple[List[Dict], bool, List[ChatCompletionMessageToolCall]]:
    if parsed_tool_calls:
        return [], False, []
    raws = extract_tool_call_strs(text, use_qwen35, tool_parser)
    if not raws:
        return [], True, []
    calls: List[ChatCompletionMessageToolCall] = []
    errors: List[Dict] = []
    for raw in raws:
        parsed, error_msg = _parse_tool_call_json(raw, tool_names)
        if parsed is None:
            errors.append(
                {
                    "role": "user",
                    "content": f"<tool_response>\n{error_msg}{tool_output_suffix}\n</tool_response>",
                }
            )
        else:
            calls.append(parsed)
    return errors, False, calls


def _truncate_tool_output(content: Optional[str], max_len: int, side: str) -> str:
    s = str(content) if content else ""
    if max_len and len(s) > max_len:
        side = (side or "middle").lower()
        if side == "left":
            s = s[:max_len] + "...(truncated)"
        elif side == "right":
            s = "(truncated)..." + s[-max_len:]
        else:
            half = max_len // 2
            s = s[:half] + "...(truncated)..." + s[-half:]
    return s


def _is_gym_tool_result(m: Any) -> bool:
    role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
    content = (m.get("content") if isinstance(m, dict) else getattr(m, "content", None)) or ""
    return role == "user" and "<tool_response>" in str(content)


def _gym_guard_state() -> "tool_guards.ToolGuardState":
    overrides: Dict[str, bool] = {}
    for flag in tool_guards.GUARD_FLAGS:
        explicit = False
        for var in (flag.name, flag.legacy):
            raw = (os.environ.get(var) or "").strip().lower() if var else ""
            if raw in tool_guards._TRUE or raw in tool_guards._FALSE:
                explicit = True
                break
        overrides[flag.attr] = flag.resolve() if explicit else False
    return tool_guards.ToolGuardState(**overrides)


def _guard_result_message(tool_call: Any, content: Optional[str]) -> ToolMessage:
    return ToolMessage(
        content=content,
        tool_call_id=str(getattr(tool_call, "id", "") or ""),
        name=tool_guards.tool_name(tool_call),
    )


async def _fixed_tool_acompletion(
    response_messages: List[Any],
    name_to_tool: Dict[str, Any],
    fixes: "tool_guards.ToolFixState",
    guards: Optional["tool_guards.ToolGuardState"] = None,
) -> List[Any]:
    guarding = guards is not None and guards.enabled
    if not (fixes.enabled or guarding):
        return await tool_acompletion(response_messages, name_to_tool)
    calls = list(getattr(response_messages[-1], "tool_calls", None) or [])
    if not calls:
        return await tool_acompletion(response_messages, name_to_tool)

    async def _run(to_run: List[Any]) -> List[Any]:
        last = copy.copy(response_messages[-1])
        last.tool_calls = to_run
        return list(await tool_acompletion(list(response_messages[:-1]) + [last], name_to_tool))

    async def _dispatch(to_run: List[Any]) -> List[Any]:
        if not guarding:
            return await _run(to_run)
        plan = guards.plan(list(to_run))
        ran = await _run(plan.to_run) if plan.to_run else []
        return guards.merge(plan, ran, _guard_result_message)

    executed = fixes.rewrite(calls)
    results = await _dispatch(executed)
    for i, again in fixes.retry_calls(executed, results):
        retried = await _dispatch([again])
        results[i] = fixes.retried(results[i], retried[0] if retried else None)
    return fixes.observe(executed, results)


async def agent_acompletion(*args, **kwargs):
    protocol = _resolve_protocol(kwargs.get("protocol"))
    if protocol.loop_rules != GYM_LOOP_RULES:
        raise ValueError(
            f"this loop runs protocols with loop_rules={GYM_LOOP_RULES!r} (nemo_gym_ourtools); "
            f"the run names protocol={protocol.name!r}."
        )
    think_scaffold = think_scaffold_for_parser(kwargs.get("tool_parser"))
    try:
        with gym_workspace():
            trajectory = None
            attempts = 0
            fix_counts: Dict[str, float] = {}
            for attempt in range(1, GYM_EMPTY_ANSWER_ATTEMPTS + 1):
                attempts = attempt
                fix_counts = {}
                trajectory = await _run_attempt(*args, **dict(kwargs), _tool_fix_counts=fix_counts)
                if gym_judged_text(trajectory, think_scaffold=think_scaffold):
                    break
                if attempt < GYM_EMPTY_ANSWER_ATTEMPTS:
                    logger.info(
                        "[gym] attempt %d/%d produced no answer text after the reasoning cut; "
                        "re-running the whole trajectory",
                        attempt,
                        GYM_EMPTY_ANSWER_ATTEMPTS,
                    )
            marker = gym_attempts_marker(attempts)
            if trajectory and is_exhaustion_marker(trajectory[-1]):
                trajectory.insert(len(trajectory) - 1, marker)
            else:
                trajectory.append(marker)
            _record_tool_fix_counts(fix_counts)
            return trajectory
    except Exception:
        logger.exception("[gym] rollout raised; re-raising to the runner")
        raise


async def _run_attempt(
    tools: Optional[List[Any]] = None,
    mcp_servers: Optional[list] = None,
    max_turns: int = 400,
    stream: bool = False,
    _acompletion: Optional[Callable] = None,
    stop_on_tool_call: bool = False,
    **kwargs,
) -> List[Union[ChatCompletionMessage, ToolMessage, Dict]]:
    assert (
        not stop_on_tool_call and not stream
    ), "The NeMo Gym loop does not support streaming or stopping on first tool call."
    if _acompletion is None:
        raise ValueError("pass _acompletion=<AsyncOpenAI client>.chat.completions.create for the served model")
    if mcp_servers:
        raise ValueError("MCP servers are not supported by this harness")

    row_messages = kwargs.pop("messages", [])
    user_question = extract_user_question(row_messages)
    tool_fix_counts: Optional[Dict[str, float]] = kwargs.pop("_tool_fix_counts", None)
    fixes = tool_guards.ToolFixState(rules=tool_guards.RULES_GYM_RL_V5)
    guards = _gym_guard_state()

    modified_tools = []
    for tool in tools or []:
        if getattr(tool, "persist_state", False) and hasattr(tool, "fresh_session"):
            modified_tools.append(tool.fresh_session())
        else:
            modified_tools.append(tool)
    tools = modified_tools

    for knob in _OTHER_LOOP_KNOBS:
        kwargs.pop(knob, None)
    max_context_tokens = kwargs.pop("max_context_tokens", 110 * 1024)
    max_tool_response_length = int(kwargs.pop("max_tool_response_length", 32768))
    tool_response_truncate_side = str(kwargs.pop("tool_response_truncate_side", "middle"))
    compaction_cfg = CompactionConfig.from_obj(kwargs.pop("compaction", None))
    model_name = kwargs.get("model")
    tools_in_request = bool(kwargs.pop("tools_in_request", True))
    _user_tool_choice = kwargs.pop("tool_choice", None)
    use_qwen35 = bool(kwargs.pop("use_qwen35", False))
    tool_parser = kwargs.pop("tool_parser", None)
    feed_reasoning_back = bool(kwargs.pop("feed_reasoning_back", False))
    think_scaffold = think_scaffold_for_parser(tool_parser)
    _bare_close_seen = False
    benchmark_name = kwargs.pop("benchmark", None)
    prompt_date = _parse_prompt_date(kwargs.pop("prompt_date", None))
    protocol = _resolve_protocol(kwargs.pop("protocol", None))
    if (
        protocol.loop_rules != GYM_LOOP_RULES
    ):
        raise ValueError(f"protocol={protocol.name!r} does not carry loop_rules={GYM_LOOP_RULES!r}")
    if tool_parser in _UNSUPPORTED_TOOL_PARSERS:
        raise ValueError(
            f"tool_parser={tool_parser!r} is not supported by the NeMo Gym loop (its turns need "
            "template rewrites this harness does not have); Gym's rules were measured with qwen3_coder."
        )
    _fold_n = gym_fold_rounds(compaction_cfg.type) if compaction_cfg else None
    if _fold_n is not None:
        raise ValueError("compaction gym_fold_<N> is not part of this harness; use gym_reset_<N>")
    _cut_fn = gym_reset
    gym_reset_n = (
        (gym_reset_rounds(compaction_cfg.type) if _fold_n is None else _fold_n)
        if compaction_cfg
        else None
    )
    if compaction_cfg and gym_reset_n is None:
        raise ValueError(
            f"compaction.type={compaction_cfg.type!r}: the NeMo Gym loop implements only "
            "gym_reset_<N> (the context reset to the last N tool rounds) and gym_fold_<N> "
            "(earlier tool responses pruned, the last N rounds' kept)."
        )
    if protocol.turns is not None and max_turns != protocol.turns:
        raise ValueError(
            f"protocol={protocol.name!r} specifies {protocol.turns} turn(s) but this run is "
            f"configured for max_turns={max_turns}. Set max_turns={protocol.turns} in the config."
        )

    if tools:
        tool_schemas = [get_json_schema(tool) for tool in tools]
        name_to_tool = {
            schema["function"]["name"]: tool for schema, tool in zip(tool_schemas, tools)
        }
    else:
        tool_schemas = None
        name_to_tool = {}
    request_tool_schemas = tool_schemas if tools_in_request else None
    system_prompt_override = protocol.system_prompt_override(now=prompt_date)
    benchmark_contract = None
    if protocol.needs_benchmark():
        raise ValueError(f"protocol {protocol.name!r} needs a per-benchmark answer contract; not supported here")
    has_python = "python_interpreter" in name_to_tool
    if system_prompt_override is None:
        raise ValueError(f"protocol {protocol.name!r} carries no system prompt; not supported here")
    system_prompt, system_prompt_id = system_prompt_override, "override"
    user_question = protocol.apply_to_question(user_question, benchmark_contract=benchmark_contract)
    messages: List[Dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_question})

    response_messages: List[Union[ChatCompletionMessage, ToolMessage, Dict]] = []
    full_trajectory: List[Union[ChatCompletionMessage, ToolMessage, Dict]] = []
    _finish_reasons: List[Tuple[Any, Optional[str]]] = []
    _timer = _NullTimer()
    exhaustion_exit = EXHAUSTION_EXIT_NONE
    compaction_count = 0
    gym_max_steps = max_turns
    gym_step = 0
    _reset_enabled = bool(gym_reset_n is not None and compaction_cfg.token_limit)
    _resets_paused_at: Optional[int] = None

    def _resets_live() -> bool:
        if not _reset_enabled:
            return False
        if _resets_paused_at is None:
            return True
        return any(_is_gym_tool_result(m) for m in response_messages[_resets_paused_at:])

    def _gym_cut(body: list, tokenizer, limit: Optional[int] = None) -> Tuple[int, list, int]:
        limit = compaction_cfg.token_limit if limit is None else limit
        keep = gym_reset_n
        new_body = _cut_fn(body, keep)
        post = count_tokens_with_tokenizer(messages, new_body, request_tool_schemas, tokenizer)
        while keep > 0 and (post > limit or gym_reset_is_noop(body, new_body)):
            keep -= 1
            new_body = _cut_fn(body, keep)
            post = count_tokens_with_tokenizer(messages, new_body, request_tool_schemas, tokenizer)
        return keep, new_body, post

    def _reset_marker(
        body: list, new_body: list, pre: int, post: int, keep: int, tail: str
    ) -> dict:
        dropped = sum(1 for m in body if _is_gym_tool_result(m)) - sum(
            1 for m in new_body if _is_gym_tool_result(m)
        )
        return {
            "role": "system",
            "content": (
                f"[compaction #{compaction_count}: {compaction_cfg.type}] "
                f"{len(body)}->{len(new_body)} msgs, {dropped} results cleared, "
                f"~{pre}->{post} tok, kept_rounds={keep}, {tail}"
            ),
        }

    while max_turns > 0:
        gym_step += 1

        _reset_tokenizer = None
        if _resets_live() and compaction_count < compaction_cfg.max_compactions:
            _reset_tokenizer = get_served_tokenizer(model_name)
            _pre_tokens = count_tokens_with_tokenizer(
                messages, response_messages, request_tool_schemas, _reset_tokenizer
            )
            if _pre_tokens > compaction_cfg.token_limit:
                _keep, new_body, post_tokens = _gym_cut(response_messages, _reset_tokenizer)
                if gym_reset_is_noop(response_messages, new_body):
                    _resets_paused_at = len(response_messages)
                    full_trajectory.append(
                        {
                            "role": "system",
                            "content": (
                                f"[compaction stop: {compaction_cfg.type}; a reset would change "
                                f"nothing at ~{_pre_tokens} tok > {compaction_cfg.token_limit}; "
                                f"resets paused at step {gym_step} until a new tool result]"
                            ),
                        }
                    )
                    _pre_tokens = 0
            if _pre_tokens > compaction_cfg.token_limit:
                compaction_count += 1
                full_trajectory.append(
                    _reset_marker(
                        response_messages,
                        new_body,
                        _pre_tokens,
                        post_tokens,
                        _keep,
                        f"pre-call at step {gym_step}, no generation discarded",
                    )
                )
                response_messages = new_body
                _resets_paused_at = None
                _timer.record_turn(
                    llm_s=0.0,
                    tools_s=0.0,
                    prompt_tokens=None,
                    completion_tokens=None,
                    tool_names=[],
                )
                max_turns -= 1
                continue

        _default_tool_choice = "none"
        _effective_tool_choice = _user_tool_choice or (
            _default_tool_choice if request_tool_schemas else None
        )
        _tool_choice_kwargs = (
            {"tool_choice": _effective_tool_choice} if _effective_tool_choice else {}
        )
        response = None
        for attempt in range(1, _POLICY_RETRY_ATTEMPTS + 1):
            try:
                with _stopwatch() as _llm_watch:
                    response = await _acompletion(
                        messages=cast_to_oai_messages(messages + response_messages),
                        **kwargs,
                        tools=request_tool_schemas,
                        **_tool_choice_kwargs,
                        stream=False,
                    )
                break
            except Exception as e:
                if "context length" in str(e).lower() or "maximum context" in str(e).lower():
                    exhaustion_exit = EXHAUSTION_EXIT_CONTEXT_OVERFLOW
                    break
                if (
                    isinstance(e, _RETRYABLE_POLICY_ERRORS)
                    and attempt < _POLICY_RETRY_ATTEMPTS
                ):
                    await asyncio.sleep(_POLICY_RETRY_BASE_DELAY_S * 2 ** (attempt - 1))
                    continue
                if (
                    response_messages
                    and isinstance(e, openai.APIStatusError)
                    and not isinstance(e, _RETRYABLE_POLICY_ERRORS)
                    and 400 <= e.status_code < 500
                ):
                    logger.warning(
                        "[gym] policy call refused with %s after %d message(s); ending the "
                        "trajectory here and keeping them: %s",
                        e.status_code,
                        len(response_messages),
                        str(e)[:500],
                    )
                    break
                raise
        if response is None:
            break
        if _user_tool_choice == "required":
            _user_tool_choice = "auto"

        response_message = response.choices[0].message
        _usage = getattr(response, "usage", None)

        if _resets_live() and compaction_count < compaction_cfg.max_compactions:
            _prompt_tokens = getattr(_usage, "prompt_tokens", None)
            if not isinstance(_prompt_tokens, int):
                _prompt_tokens = 0
            if _prompt_tokens > compaction_cfg.token_limit:
                _keep, new_body, post_tokens = _gym_cut(response_messages, _reset_tokenizer)
                compaction_count += 1
                full_trajectory.append(
                    _reset_marker(
                        response_messages,
                        new_body,
                        _prompt_tokens,
                        post_tokens,
                        _keep,
                        f"generation discarded at step {gym_step}",
                    )
                )
                response_messages = new_body
                _resets_paused_at = None
                _timer.record_turn(
                    llm_s=_llm_watch.seconds,
                    tools_s=0.0,
                    prompt_tokens=getattr(_usage, "prompt_tokens", None),
                    completion_tokens=getattr(_usage, "completion_tokens", None),
                    tool_names=[],
                )
                max_turns -= 1
                continue

        _dump = response_message.model_dump()
        assistant_msg = ChatCompletionMessage(**_dump, id=str(uuid4()))
        _finish_reasons.append((assistant_msg, _finish_reason(response)))
        _visible_fields = {
            k: v for k, v in _dump.items() if k not in ("reasoning_content", "reasoning")
        }
        _visible_fields["content"] = (
            _dump.get("content")
            if feed_reasoning_back
            else _content_without_reasoning(_dump.get("content"))
        )
        _visible = ChatCompletionMessage(**_visible_fields, id=assistant_msg.id)
        response_messages.append(_visible)
        full_trajectory.append(assistant_msg)

        parsed_tools: List[ChatCompletionMessageToolCall] = []

        def _record_turn(tools_s: float) -> None:
            _timer.record_turn(
                llm_s=_llm_watch.seconds,
                tools_s=tools_s,
                prompt_tokens=getattr(_usage, "prompt_tokens", None),
                completion_tokens=getattr(_usage, "completion_tokens", None),
                tool_names=[
                    (tc.function.name if tc.function else "unknown") for tc in (parsed_tools or [])
                ],
            )

        content = response_message.content or ""
        follow_up_messages, finished, parsed_tools = _parse_gym(
            content,
            set(name_to_tool.keys()),
            response_messages[-1].tool_calls,
            use_qwen35,
            tool_parser,
            tool_output_suffix=gym_turns_remaining_suffix(gym_step, gym_max_steps),
        )
        _bare_close_seen = _bare_close_seen or gym_bare_close(content)
        _under_scaffold = bool(think_scaffold) and _bare_close_seen
        if finished and _finish_reason(response) != "length":
            _text_after_think = gym_reasoning_cut(content, think_scaffold=_under_scaffold)
            _has_reasoning = bool(
                (getattr(response_message, "reasoning_content", None) or "").strip()
                or (getattr(response_message, "reasoning", None) or "").strip()
                or "</think>" in content
                or (_under_scaffold and content.strip())
            )
            if not _text_after_think and _has_reasoning:
                logger.info(
                    "[gym] step %d: reasoning-only turn; spending the step and re-sampling "
                    "with nothing fed back",
                    gym_step,
                )
                response_messages.pop()
                _record_turn(0.0)
                max_turns -= 1
                continue

        if not (response_messages[-1].tool_calls or parsed_tools) and not finished:
            logger.info(
                "[gym] step %d: 0 tool calls parsed; content[:200]=%r",
                gym_step,
                content[:200],
            )

        if _finish_reason(response) == "length":
            _record_turn(0.0)
            break
        if finished:
            _record_turn(0.0)
            break

        _tools_started = time.monotonic()
        if response_messages[-1].tool_calls:
            tool_messages = await _fixed_tool_acompletion(
                response_messages, name_to_tool, fixes, guards
            )
        elif parsed_tools:
            response_messages[-1].tool_calls = parsed_tools
            tool_messages = await _fixed_tool_acompletion(
                response_messages, name_to_tool, fixes, guards
            )
            response_messages[-1].tool_calls = None
        else:
            tool_messages = None
        _record_turn(time.monotonic() - _tools_started)

        if tool_messages:
            truncated = [
                _truncate_tool_output(
                    getattr(tm, "content", None),
                    max_tool_response_length,
                    tool_response_truncate_side,
                )
                for tm in tool_messages
            ]
            _note = gym_system_note(gym_step, gym_max_steps)
            _suffix = gym_turns_remaining_suffix(gym_step, gym_max_steps)
            tool_dicts = [
                {
                    "role": "user",
                    "content": "<tool_response>\n"
                    + text
                    + _suffix
                    + (_note if (_note and i == len(truncated) - 1) else "")
                    + "\n</tool_response>",
                }
                for i, text in enumerate(truncated)
            ]
            follow_up_messages = follow_up_messages + tool_dicts

        if max_context_tokens:
            tokenizer = get_served_tokenizer(model_name)
            total_tokens = count_tokens_with_tokenizer(
                messages,
                response_messages + follow_up_messages,
                request_tool_schemas,
                tokenizer,
            )
            if total_tokens > max_context_tokens:
                _pre_body = response_messages + follow_up_messages
                changed = False
                if gym_reset_n is not None:
                    _keep, new_body, post_tokens = _gym_cut(
                        _pre_body, tokenizer, limit=max_context_tokens
                    )
                    changed = not gym_reset_is_noop(_pre_body, new_body)
                if changed and compaction_count < compaction_cfg.max_compactions:
                    compaction_count += 1
                    full_trajectory += follow_up_messages
                    full_trajectory.append(
                        _reset_marker(
                            _pre_body,
                            new_body,
                            total_tokens,
                            post_tokens,
                            _keep,
                            f"hard window {max_context_tokens} at step {gym_step}",
                        )
                    )
                    response_messages = new_body
                    max_turns -= 1
                    continue
                if compaction_cfg:
                    full_trajectory.append(
                        {
                            "role": "system",
                            "content": (
                                f"[compaction stop: {compaction_cfg.type}; "
                                f"~{total_tokens} tok > cap {max_context_tokens}]"
                            ),
                        }
                    )
                full_trajectory += follow_up_messages
                response_messages += follow_up_messages
                exhaustion_exit = EXHAUSTION_EXIT_TOKEN_BUDGET
                break

        response_messages += follow_up_messages
        full_trajectory += follow_up_messages
        max_turns -= 1
    else:
        exhaustion_exit = EXHAUSTION_EXIT_TURN_CAP

    _timer.flush(
        trajectory_id=next(
            (getattr(m, "id", None) for m in full_trajectory if getattr(m, "id", None)),
            None,
        )
    )
    for _msg, _fr in _finish_reasons:
        if _fr is None:
            continue
        try:
            setattr(_msg, "finish_reason", _fr)
        except Exception:
            logger.warning("[gym] could not stamp finish_reason=%s on an assistant turn", _fr)
    full_trajectory.append(system_prompt_marker(system_prompt_id, system_prompt))
    full_trajectory.append(tool_call_policy_marker(tool_parser, None, "execute_all", use_qwen35))
    full_trajectory.append(protocol_marker(protocol.name))
    full_trajectory.append(exhaustion_marker(exhaustion_exit))
    if tool_fix_counts is not None:
        tool_fix_counts.update(fixes.metrics())
        tool_fix_counts.update(guards.metrics())
    return full_trajectory
