"""Message types and tool dispatch (port of the original tool library completions.py / tools/base.py.

`tool_acompletion` runs every pending call of the last assistant message and returns one ToolMessage per call.
The error texts a call can produce (JSONDecodeError, ToolNotFoundError, ValidationError, ToolTimeoutError, a
tool's own LLMToolException) are the model-visible strings of the internal harness, byte for byte.
"""
import asyncio
import contextvars
import functools
import inspect
import json
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Union

from openai.types.chat import ChatCompletionMessage as OAIChatCompletionMessage
from openai.types.chat import ChatCompletionMessageToolCall, ChatCompletionSystemMessageParam
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, validate_call

from .errors import LLMToolException


class ToolMessage(BaseModel):
    content: Optional[str]
    role: Literal["tool"] = "tool"
    tool_call_id: str
    name: Optional[str] = None
    is_error: Optional[bool] = None


class UserMessage(BaseModel):
    content: Optional[str]
    role: Literal["user"] = "user"


class ChatCompletionMessage(OAIChatCompletionMessage):
    id: Optional[str] = None
    reasoning_content: Optional[str] = None


Message = Annotated[
    Union[UserMessage, ToolMessage, ChatCompletionMessage, ChatCompletionSystemMessageParam],
    Field(discriminator="role"),
]


def _serialize_tool_response_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, BaseModel):
        return content.model_dump_json(by_alias=True)
    if isinstance(content, (dict, list)):
        return json.dumps(content, ensure_ascii=False, default=str)
    if is_dataclass(content) and not isinstance(content, type):
        return json.dumps(asdict(content), ensure_ascii=False, default=str)
    return str(content)


def cast_to_oai_messages(messages: List[Any]) -> List[Dict[str, Any]]:
    """Messages as the dicts sent to the server (`id` and `is_error` dropped). The internal version also strips
    MCP `_meta` from tool-role messages; this loop sends tool results as user turns, so it has none."""
    return [
        m.model_dump(exclude={"id", "is_error"}) if isinstance(m, BaseModel) else m for m in messages
    ]


def cast_to_message(obj: Union[Message, Dict[str, Any], BaseModel]) -> Message:
    if isinstance(obj, (UserMessage, ToolMessage, ChatCompletionMessage)):
        return obj
    if isinstance(obj, BaseModel):
        obj = obj.model_dump()
    if isinstance(obj, dict):
        return TypeAdapter(Message).validate_python(obj)
    raise ValueError(f"Could not cast object of type {type(obj)} to a Message.")


def get_pending_tool_calls(
    messages: List[Union[Message, Dict[str, Any]]],
) -> List[ChatCompletionMessageToolCall]:
    executed_tool_call_ids = set()

    for message in reversed(messages):
        message = cast_to_message(message)

        if isinstance(message, ToolMessage):
            executed_tool_call_ids.add(message.tool_call_id)
        elif isinstance(message, UserMessage):
            if executed_tool_call_ids:
                raise ValueError(
                    "Received invalid message history where tool calls follow a user message instead of a tool message."
                )
            return []
        elif isinstance(message, ChatCompletionMessage):
            tool_calls = []
            for tool_call in message.tool_calls or []:
                if tool_call.id not in executed_tool_call_ids:
                    tool_calls.append(tool_call)
            return tool_calls
        elif (
            hasattr(message, "role") and message.role == "system" or message.get("role") == "system"
        ):
            return []
        else:
            raise ValueError(
                f"Unknown message or invalid payload. Got type {type(message)} with payload {message}."
            )

    return []


def get_json_schema(tool: Any) -> Dict[str, Any]:
    """The schema sent to the server for `tool`: its `json_schema` attribute (the exact schema the internal
    harness sent, checked against recorded requests)."""
    return tool.json_schema


_TOOL_EXECUTOR: Optional[ThreadPoolExecutor] = None


def get_tool_executor() -> Optional[ThreadPoolExecutor]:
    """The thread pool sync tools run in (None = asyncio's default)."""
    return _TOOL_EXECUTOR


def configure_tool_executor(max_workers: int) -> ThreadPoolExecutor:
    global _TOOL_EXECUTOR
    _TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dr_eval_tool")
    return _TOOL_EXECUTOR


# Port of the original tool library tools/base.py:as_async_tool: a sync tool runs in the pool with a copy of the caller's context.
def as_async_tool(tool: Any) -> Callable:
    if isinstance(tool, types.FunctionType):
        if inspect.iscoroutinefunction(tool):
            return tool

        @functools.wraps(tool)
        async def async_function_wrapper(**kwargs):
            loop = asyncio.get_event_loop()
            ctx = contextvars.copy_context()
            return await loop.run_in_executor(
                get_tool_executor(), lambda: ctx.run(lambda: tool(**kwargs))
            )

        return async_function_wrapper

    else:
        if inspect.iscoroutinefunction(tool.__call__):
            return tool

        @functools.wraps(tool.__class__.__call__)
        async def async_method_wrapper(**kwargs):
            loop = asyncio.get_event_loop()
            ctx = contextvars.copy_context()
            return await loop.run_in_executor(
                get_tool_executor(), lambda: ctx.run(lambda: tool(**kwargs))
            )

        sig = inspect.signature(async_method_wrapper)
        params = [p for p in sig.parameters.values() if p.name != "self"]
        async_method_wrapper.__signature__ = sig.replace(parameters=params)

        setattr(tool, "__call__", async_method_wrapper)
        return tool


# Port of the original tool library completions.py:_get_tool_response_message_async (no cassette, no character limit: the
# loop truncates tool output itself).
async def _get_tool_response_message_async(
    tool_call: Union[ChatCompletionMessageToolCall, dict],
    name_to_tool: Dict[str, Any],
    tool_response_timeout: Optional[float] = None,
) -> ToolMessage:
    is_error = False

    if isinstance(tool_call, dict):
        tool_call = ChatCompletionMessageToolCall.model_validate(tool_call)

    try:
        kwargs = json.loads(tool_call.function.arguments)
        if not isinstance(kwargs, dict):
            return ToolMessage(
                role="tool",
                content=f"ValidationError: Function arguments must be a dictionary, got {type(kwargs).__name__}",
                tool_call_id=tool_call.id,
                name=tool_call.function.name,
                is_error=True,
            )
        tool = as_async_tool(name_to_tool[tool_call.function.name])
        if is_dataclass(tool) or not isinstance(tool, types.FunctionType):
            result = validate_call(tool.__call__)(**kwargs)
        else:
            result = validate_call(tool)(**kwargs)
        content = await asyncio.wait_for(result, timeout=tool_response_timeout)

    except json.JSONDecodeError as e:
        content, is_error = f"JSONDecodeError: {e}", True
    except KeyError:
        content, is_error = (
            f"ToolNotFoundError: {tool_call.function.name} not found in the list of available tools",
            True,
        )
    except ValidationError as e:
        content, is_error = f"ValidationError: {e}", True
    except asyncio.TimeoutError:
        content, is_error = (
            f"ToolTimeoutError: {tool_call.function.name} exceeded timeout of {tool_response_timeout} seconds",
            True,
        )
    except LLMToolException as e:
        content, is_error = str(e), True

    content = _serialize_tool_response_content(content)
    return ToolMessage(
        role="tool",
        content=content,
        tool_call_id=tool_call.id,
        name=tool_call.function.name,
        is_error=is_error,
    )


# Port of the original tool library completions.py:tool_acompletion (name_to_tool form).
async def tool_acompletion(
    messages: List[Union[Message, Dict[str, Any]]],
    name_to_tool: Dict[str, Any],
    tool_response_timeout: Optional[float] = None,
) -> List[ToolMessage]:
    tool_calls = get_pending_tool_calls(messages)
    if not tool_calls:
        return []
    return await asyncio.gather(
        *(
            _get_tool_response_message_async(tool_call, name_to_tool, tool_response_timeout)
            for tool_call in tool_calls
        )
    )
