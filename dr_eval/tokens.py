"""Prompt token counting for the context reset (port of the original harness).

The count renders the served model's own chat template and encodes the text, so it matches the prompt vLLM
builds. The tokenizer is loaded from the served model name (or DR_SERVED_TOKENIZER), at the Hugging Face
revision DR_SERVED_TOKENIZER_REVISION when that is set (scripts/run_eval.py sets it). If it cannot be
loaded, the count falls back to Qwen/Qwen3-8B with a warning, as the internal harness did; the reset point
is then wrong, so make sure the model's tokenizer loads.
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional

from .markers import _maybe_model_dump

logger = logging.getLogger(__name__)


_served_tokenizers: Dict[str, Any] = {}

# Hugging Face revision of the Qwen/Qwen3-8B fallback tokenizer (a pinned commit).
_FALLBACK_TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def get_served_tokenizer(model_name: Optional[str] = None):
    import sys

    from transformers import AutoTokenizer

    key = model_name or "Qwen/Qwen3-8B"
    load_from = os.environ.get("DR_SERVED_TOKENIZER", "").strip() or key
    if key not in _served_tokenizers:
        try:
            _served_tokenizers[key] = AutoTokenizer.from_pretrained(
                load_from,
                trust_remote_code=True,
                revision=os.environ.get("DR_SERVED_TOKENIZER_REVISION", "").strip() or None,
            )
        except Exception as e:
            print(
                f"[tokenizer] WARNING: could not load tokenizer '{load_from}' for served model '{key}' "
                f"({type(e).__name__}: {e}); falling back to Qwen/Qwen3-8B. The context-budget "
                f"check will mis-count for Qwen3.5 checkpoints -> may overflow/400/drop samples.",
                file=sys.stderr,
                flush=True,
            )
            try:
                if "Qwen/Qwen3-8B" not in _served_tokenizers:
                    _served_tokenizers["Qwen/Qwen3-8B"] = AutoTokenizer.from_pretrained(
                        "Qwen/Qwen3-8B", revision=_FALLBACK_TOKENIZER_REVISION
                    )
                _served_tokenizers[key] = _served_tokenizers["Qwen/Qwen3-8B"]
            except Exception as e2:
                print(
                    f"[tokenizer] WARNING: fallback Qwen/Qwen3-8B also failed "
                    f"({type(e2).__name__}: {e2}); budget check disabled for '{key}'.",
                    file=sys.stderr,
                    flush=True,
                )
                _served_tokenizers[key] = None
    return _served_tokenizers[key]


def _normalize_tool_call_arguments(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = []
    for message in messages:
        tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
        if not tool_calls:
            normalized.append(message)
            continue
        new_calls = []
        for call in tool_calls:
            function = (call or {}).get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                new_calls.append(call)
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, (dict, list)):
                new_calls.append(call)
                continue
            if arguments:
                try:
                    parsed = json.loads(arguments)
                except (TypeError, ValueError):
                    parsed = {}
            else:
                parsed = {}
            new_calls.append(
                {**call, "function": {**function, "arguments": {} if parsed is None else parsed}}
            )
        normalized.append({**message, "tool_calls": new_calls})
    return normalized


def count_tokens_with_tokenizer(
    input_messages: List[Dict[str, Any]],
    response_messages: List[Any],
    tool_schemas: Optional[List[Dict[str, Any]]],
    tokenizer: Optional[Any],
) -> int:
    if tokenizer is None:
        return 0

    messages = input_messages + [_maybe_model_dump(m) for m in response_messages]
    messages = _normalize_tool_call_arguments(messages)
    messages = [
        {**m, "content": ""} if isinstance(m, dict) and m.get("content") is None else m
        for m in messages
    ]
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tools=tool_schemas,
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception as e:
        logger.warning(
            "count_tokens_with_tokenizer: apply_chat_template failed (%s); using fallback estimate",
            e,
        )
        parts: List[str] = []
        if tool_schemas:
            parts.append(json.dumps(tool_schemas, default=str))
        for m in messages:
            if not isinstance(m, dict):
                continue
            if m.get("content"):
                parts.append(str(m["content"]))
            for tc in m.get("tool_calls") or []:
                parts.append(json.dumps(tc, default=str))
        return len(tokenizer.encode("\n".join(parts), add_special_tokens=False)) if parts else 0
    return len(tokenizer.encode(text, add_special_tokens=False))
