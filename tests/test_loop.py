"""Offline tests of the agent loop rules with a scripted model and scripted tools (no network, no GPU)."""
import json
from typing import List, Union

import pytest
from openai.types.chat import ChatCompletion
from openai.types.chat import ChatCompletionMessage as OAIMsg
from openai.types.chat.chat_completion import Choice

from dr_eval import loop, protocol
from dr_eval.compaction import gym_reset
from dr_eval.errors import LLMToolException
from dr_eval.parsing import extract_tool_call_strs

RULES = {
    "DR_SEARCH_RETRY_UNQUOTED": "1", "DR_PYTHON_PREIMPORTS": "1", "DR_PYTHON_EMPTY_OUTPUT_HINT": "1",
    "DR_TOOL_DEDUP": "1", "DR_VISIT_DENY_SEARCH_ENGINES": "1", "DR_VISIT_BOTCHECK_ERROR": "1",
    "DR_SEARCH_STRIP_QUOTES": "0",
}
SEARCH_SCHEMA = {"type": "function", "function": {"name": "search", "description": "Search.", "parameters": {
    "type": "object", "properties": {"query": {"type": "array", "items": {"type": "string"}}},
    "required": ["query"]}}}
QUESTION = [{"role": "user", "content": "Which year?"}]


def call(query):
    return ("I should search.\n</think>\n<tool_call>\n<function=search>\n<parameter=query>\n"
            + json.dumps(query) + "\n</parameter>\n</function>\n</tool_call>")


ANSWER = "Done.\n</think>\nExplanation: found it\nExact Answer: 1999\nConfidence: 90%"


class FakeSearch:
    name = "search"
    json_schema = SEARCH_SCHEMA

    def __init__(self, results):
        self.results, self.calls = results, []

    def __call__(self, query: Union[str, List[str]]) -> str:
        if isinstance(query, str) and query.startswith("["):
            query = json.loads(query)
        self.calls.append(query)
        out = self.results.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def model(turns, log):
    seq = list(turns)

    async def _acompletion(**kw):
        log.append(kw)
        content = seq.pop(0)
        finish = "stop"
        if isinstance(content, tuple):
            content, finish = content
        return ChatCompletion(id="x", object="chat.completion", created=0, model="m", choices=[
            Choice(index=0, finish_reason=finish, message=OAIMsg(role="assistant", content=content))])
    return _acompletion


def kwargs(**over):
    kw = dict(model="test", max_tokens=32768, temperature=1.0, top_p=0.95, tool_parser="qwen3_coder",
              use_qwen35=True, protocol="nemo_gym_ourtools", max_context_tokens=None,
              max_tool_response_length=140000, feed_reasoning_back=True, compaction=None, max_turns=400,
              prompt_date="2026-11-13")
    kw.update(over)
    return kw


@pytest.fixture(autouse=True)
def _rules(monkeypatch):
    for k, v in RULES.items():
        monkeypatch.setenv(k, v)


async def test_request_head_and_tool_round():
    log = []
    tool = FakeSearch(["A Google search for 'x' found 1 results:\n\n## Web Results\n1. hit"])
    traj = await loop.agent_acompletion(messages=QUESTION, tools=[tool],
                                        _acompletion=model([call(["x"]), ANSWER], log), **kwargs())
    first = log[0]["messages"]
    assert first[0]["content"] == protocol.NEMO_GYM_SYSTEM_PROMPT.replace("{date}", "2026-11-13")
    assert first[1]["content"] == "Which year?" + protocol.NEMO_GYM_QUERY_SUFFIX
    assert log[0]["tool_choice"] == "none" and log[0]["tools"] == [SEARCH_SCHEMA]
    second = log[1]["messages"]
    assert second[2]["content"] == call(["x"])  # past reasoning fed back
    assert second[3] == {"role": "user", "content": "<tool_response>\nA Google search for 'x' found 1 results:"
                         "\n\n## Web Results\n1. hit\n\n[399 turns remaining out of 400]\n</tool_response>"}
    assert traj[-1]["content"] == "<exhaustion_exit>none</exhaustion_exit>"
    assert any(m.get("content") == "<gym_attempts>1</gym_attempts>" for m in traj if isinstance(m, dict))


async def test_quoted_zero_result_search_is_retried_unquoted():
    log = []
    tool = FakeSearch([LLMToolException("No results found for query: '\"exact phrase\"'. Use a less specific query."),
                       "A Google search for 'exact phrase' found 1 results:\n\n## Web Results\n1. hit"])
    await loop.agent_acompletion(messages=QUESTION, tools=[tool],
                                 _acompletion=model([call(['"exact phrase"']), ANSWER], log), **kwargs())
    assert tool.calls == [['"exact phrase"'], ["exact phrase"]]
    result = log[1]["messages"][3]["content"]
    assert "query returned 0 results; the results below are for the same query without quotes" in result


async def test_repeat_call_is_served_from_memory():
    log = []
    tool = FakeSearch(["first result"])
    await loop.agent_acompletion(messages=QUESTION, tools=[tool],
                                 _acompletion=model([call(["x"]), call(["x"]), ANSWER], log), **kwargs())
    assert tool.calls == [["x"]]
    assert "Duplicate call" in log[2]["messages"][5]["content"]


async def test_empty_answer_reruns_whole_trajectory():
    log = []
    cut = ("Reasoning ends, then the output cap.\n</think>\n", "length")  # no answer text: re-run
    traj = await loop.agent_acompletion(messages=QUESTION, tools=[FakeSearch([])],
                                        _acompletion=model([cut, cut, ANSWER], log), **kwargs())
    assert any(m.get("content") == "<gym_attempts>3</gym_attempts>" for m in traj if isinstance(m, dict))


def test_parser_reads_function_xml():
    raws = extract_tool_call_strs(call(["a", "b"]), True, "qwen3_coder")
    assert json.loads(raws[0]) == {"name": "search", "arguments": {"query": '["a", "b"]'}}


def test_reset_keeps_last_rounds_as_call_markup():
    body = []
    for i in range(5):
        body += [{"role": "assistant", "content": f"reason {i}</think>\n<tool_call>\n<function=search>{i}</function>\n</tool_call>"},
                 {"role": "user", "content": f"<tool_response>\nr{i}\n</tool_response>"}]
    kept = gym_reset(body, 3)
    assert [m["content"] for m in kept[::2]] == [f"<tool_call>\n<function=search>{i}</function>\n</tool_call>" for i in (2, 3, 4)]
    assert len(kept) == 6
