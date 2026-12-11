"""Tool-call parsing for the qwen3_coder / Qwen3.5 `<function=...>` XML format (port of the original harness,
itself a port of the SkyRL training parser) and the JSON-to-call step (port of the original agent loop).

The eval's server ran no tool parser, so every call is read here, out of the message content, the way training
read it.
"""
import json
import re
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function


_SKYRL_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*?)$", re.DOTALL)


_SKYRL_FUNCTION_RE = re.compile(r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL)


_SKYRL_PARAMETER_RE = re.compile(
    r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)", re.DOTALL
)


def _skyrl_qwen35_function_bodies(model_output: str) -> List[str]:
    matched = _SKYRL_TOOL_CALL_RE.findall(model_output)
    raw_tool_calls = [m[0] if m[0] else m[1] for m in matched]
    if not raw_tool_calls:
        raw_tool_calls = [model_output]
    bodies: List[str] = []
    for tc in raw_tool_calls:
        for m in _SKYRL_FUNCTION_RE.findall(tc):
            bodies.append(m[0] if m[0] else m[1])
    return bodies


def _skyrl_qwen35_body_to_json(body: str) -> Optional[str]:
    end = body.find(">")
    if end == -1:
        return None
    name = body[:end]
    arguments: Dict[str, str] = {}
    for match_text in _SKYRL_PARAMETER_RE.findall(body[end + 1 :]):
        idx = match_text.index(">")
        value = str(match_text[idx + 1 :])
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        arguments[match_text[:idx]] = value
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def _parse_tool_call_json(
    raw_json: str, tool_names: set
) -> Tuple[Optional[ChatCompletionMessageToolCall], Optional[str]]:
    try:
        tool_call = json.loads(raw_json)
    except json.JSONDecodeError:
        try:
            tool_call = json.loads(raw_json.replace("\\", "\\\\"))
        except json.JSONDecodeError:
            return (
                None,
                f"Parsing failed: tool call is not valid dict object. Tool call: {raw_json}",
            )

    if not isinstance(tool_call, dict):
        return (
            None,
            f"Parsing failed: tool call must be a dict object. Tool call: {raw_json}",
        )

    if "name" not in tool_call or "arguments" not in tool_call:
        return (
            None,
            f"Parsing failed: 'name' and 'arguments' are required in the tool call, but not found. Tool call: {raw_json}",
        )

    tool_name = tool_call["name"]
    if tool_name not in tool_names:
        return (
            None,
            f"Parsing failed: tool '{tool_name}' is not in the tool list {list(tool_names)}. Tool call: {raw_json}",
        )

    return (
        ChatCompletionMessageToolCall(
            id=f"call_{uuid4().hex[:24]}",
            type="function",
            function=Function(
                name=tool_name,
                arguments=json.dumps(tool_call["arguments"]),
            ),
        ),
        None,
    )


# Port of the original harness's extract_tool_call_strs, cut to the two parser ids that read the
# `<function=...>` XML (the only ones this model and the Table 2 setting use).
def extract_tool_call_strs(
    content: str, use_qwen35: bool = False, tool_parser: Optional[str] = None
) -> List[str]:
    parser = (
        tool_parser
        if (tool_parser and tool_parser != "auto")
        else ("qwen35_xml" if use_qwen35 else "hermes")
    )
    if parser in ("qwen35_xml", "qwen3_coder"):
        if "<function=" not in content:
            return []
        try:
            bodies = _skyrl_qwen35_function_bodies(content)
            calls = [_skyrl_qwen35_body_to_json(b) for b in bodies]
            return [c for c in calls if c is not None]
        except Exception:
            return []
    raise ValueError(f"unsupported tool_parser {parser!r}; this harness reads qwen3_coder / qwen35_xml only")
