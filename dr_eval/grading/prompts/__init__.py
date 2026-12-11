"""One module per judge prompt, indexed by mode.

Each module keeps the prompt template, the response format the judge is asked for, and the
parser that turns the reply into a verdict together, so a template and a parser cannot drift
apart. Only the four modes the Table 2 grader uses are ported.

Each module exposes:
    MODE      the key it is registered under
    build(question, correct_answer, response, **extra) -> dict
              the judge request body: messages, plus response_format where the protocol
              asks for structured output. Sampling is NOT set here; the profile sets it.
    parse(judge_response) -> bool
              the reply reduced to correct/incorrect
and MAY expose:
    is_unusable(judge_response, correct_answer) -> bool
              true when a reply arrived and parsed but still cannot be scored, so the
              caller asks the judge again.
"""

from __future__ import annotations

from . import deepsearchqa, deepsearchqa_prose_tolerant, equivalence_strict, hle

# Port of the original harness (four modes only).
PROMPTS = {m.MODE: m for m in (hle, equivalence_strict, deepsearchqa, deepsearchqa_prose_tolerant)}


# Port of the original harness's build.
def build(mode: str, question: str, correct_answer: str, response: str, **extra) -> dict:
    """Build the judge request body for `mode`. Raises KeyError on an unknown mode."""
    return PROMPTS[mode].build(question, correct_answer, response, **extra)


# Port of the original harness's parse.
def parse(mode: str, judge_response, *gold) -> bool:
    """Reduce a judge reply to a verdict using `mode`'s own parser. A parser that sets
    PARSE_TAKES_GOLD (DeepSearchQA) also gets the gold, when the caller passes one."""
    module = PROMPTS[mode]
    if gold and getattr(module, "PARSE_TAKES_GOLD", False):
        return module.parse(judge_response, gold[0])
    return module.parse(judge_response)


# Port of the original harness's is_unusable.
def is_unusable(mode: str, judge_response, correct_answer) -> bool:
    """True when `mode` reports that this reply cannot be scored for this gold.

    False for any module without the hook.
    """
    hook = getattr(PROMPTS[mode], "is_unusable", None)
    return bool(hook(judge_response, correct_answer)) if hook is not None else False


# Port of the original harness's extracted_answer.
def extracted_answer(mode: str, judge_response) -> "str | None":
    """The answer the judge itself extracted, for modes that report it. None for all four
    modes ported here (only the NeMo Gym BrowseComp grader has the hook)."""
    hook = getattr(PROMPTS[mode], "extracted_answer", None)
    return hook(judge_response) if hook is not None else None


__all__ = ["PROMPTS", "build", "parse", "is_unusable", "extracted_answer"]
