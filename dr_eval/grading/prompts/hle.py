"""HLE and BrowseComp: the structured extract-and-judge rubric.

Both benchmarks use this template. Upstream ships the same text in two places, the
HLE judge script and simple-evals' browsecomp_eval.py, so one module serves both.

Sources:
  https://github.com/centerforaisafety/hle/blob/main/hle_eval/run_judge_results.py
  https://github.com/openai/simple-evals/blob/main/browsecomp_eval.py

Known open question (2026-07-29): an automated fetch of the upstream text reported a
blank line before `confidence:` that this copy does not have. The difference was not
confirmed against the raw bytes, and every historical grade used the text below, so
it is left alone rather than changed on unverified evidence. Confirming it is a
tracked follow-up; a real difference would mean re-grading, not a silent edit."""

from __future__ import annotations

import re
import json as json_module

# Port of the original harness.
MODE = "hle"

GRADER_TEMPLATE = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available."""


# The verdict line the template asks for, read two ways.
#
# _VERDICT_LINE is line-anchored and is tried FIRST. An unanchored search for
# "correct:" also matches the tail of the word "incorrect", and the template asks the
# judge to explain "why the extracted_final_answer is correct or incorrect" one field
# ABOVE the verdict. So a judge writing "the extracted answer is incorrect: yes, units
# differ" in its reasoning and then "correct: no" on its verdict line was graded as a
# CORRECT verdict: the reasoning text matched first and yielded "yes". A judge that
# writes "incorrect: yes" in prose must never read as a correct verdict.
#
# _VERDICT_WORD is the fallback for a reply that puts the verdict mid-line. The \b is
# what makes it safe: "n" and "c" are both word characters, so there is no word
# boundary inside "incorrect" and the pattern cannot match there.
#
# Both patterns are applied to a copy with markdown emphasis and quoting removed, so
# ``**correct**: yes``, ``**correct:** yes`` and ``correct: "yes"`` all reduce to the one
# shape instead of needing a pattern per variant. Judges asked for a plain-text rubric
# bold these labels often enough that the reference BrowseComp-ZH runner allows for it
# explicitly (https://github.com/PALIN2018/BrowseComp-ZH/blob/main/run.py, the
# ``\*{0,2}correct\*{0,2}`` in its answer regex). This matters most for the graders that
# attach no response_format -- BrowseComp-ZH is one -- where a stricter pattern reads every
# bolded verdict as "no" and looks like a model scoring zero.
_EMPHASIS = re.compile(r"[*\"']")
_VERDICT_LINE = re.compile(r"^\s*correct\s*:\s*(yes|no)", re.MULTILINE | re.IGNORECASE)
_VERDICT_WORD = re.compile(r"\bcorrect\s*:\s*(yes|no)", re.IGNORECASE)

JUDGEMENT_SCHEMA = {'type': 'json_schema', 'json_schema': {'name': 'HLEJudgement', 'strict': True, 'schema': {'type': 'object', 'properties': {'extracted_final_answer': {'type': 'string', 'description': "The final exact answer extracted from the response. 'None' if no answer found."}, 'reasoning': {'type': 'string', 'description': 'Explanation of why the extracted answer is correct or incorrect.'}, 'correct': {'type': 'string', 'enum': ['yes', 'no'], 'description': 'Whether the extracted answer matches the correct answer.'}, 'confidence': {'type': 'integer', 'description': 'Confidence score between 0 and 100 from the response.'}}, 'required': ['extracted_final_answer', 'reasoning', 'correct', 'confidence'], 'additionalProperties': False}}}


def build(question: str, correct_answer: str, response: str, **_extra) -> dict:
    """The judge request body for one sample."""
    return {
        "messages": [
            {
                "role": "user",
                "content": GRADER_TEMPLATE.format(
                    question=question, correct_answer=correct_answer, response=response
                ),
            }
        ],
        "response_format": JUDGEMENT_SCHEMA,
    }


def parse(judge_response) -> bool:
    """Parse an HLE/BrowseComp judgement, as JSON or as plain text. Never raises.

    The non-string guard is load-bearing, not defensive boilerplate. Without it this
    function crashed the WHOLE grading pass on a single null reply: `json.loads(None)`
    raises TypeError, the handler caught it, and then `re.search(..., None)` inside that
    handler raised TypeError again, uncaught. A judge that returns `content=None` (an
    empty completion, a content filter, a refusal) therefore aborted grading for every
    remaining row rather than marking one row as a judge error.

    That is not hypothetical: it killed a grading pass and left 114 of 139 rows carrying
    the never-graded placeholder, which the aggregate then reported as a plausible-looking
    pass@1 of 0.0791. This module's two benchmarks, HLE and BrowseComp, were the only ones
    exposed, because every other prompt module already guarded its parser.

    The plain-text path reads the VERDICT LINE, not the first "correct:" anywhere in the
    reply. See _VERDICT_LINE: the unanchored form matched inside the word "incorrect",
    so a "no" verdict whose reasoning contained "incorrect: yes" scored as a pass.
    """
    if not isinstance(judge_response, str) or not judge_response.strip():
        return False
    try:
        result = json_module.loads(judge_response)
        if isinstance(result, dict):
            return str(result.get("correct", "no")).lower() == "yes"
    except (json_module.JSONDecodeError, TypeError, ValueError):
        pass
    normalized = _EMPHASIS.sub("", judge_response)
    match = _VERDICT_LINE.search(normalized) or _VERDICT_WORD.search(normalized)
    return bool(match) and match.group(1).lower() == "yes"
