"""An equivalence check whose verdict cannot be mis-parsed.

WHY THIS EXISTS
    The plain equivalence grader (see equivalence.py) asks the judge for the bare word
    "Correct" or "Incorrect" and then decides by substring-testing the whole reply
    against three literals. Any negative phrased around those literals reads as a pass:
    "not entirely correct", "partially correct only" and "almost correct, but the date
    differs" all score CORRECT. Four of four such phrasings were confirmed to do so.

    Patching the parser alone leaves the real problem in place, which is that the
    protocol never asked for a machine-checkable answer. This asks for one: a delimited
    verdict token on its own final line, whose two values are not substrings of each
    other, parsed anchored and failing closed.

    Fixing it at the prompt costs a deviation from the community equivalence check, so
    it is a separate mode rather than a change to the existing one, and only profiles
    that opt in use it. Scores from the two modes are not interchangeable.
"""

from __future__ import annotations

import re

# Port of the original harness.
MODE = "equivalence_strict"

# Deliberate differences from the plain equivalence prompt, each closing one way the
# reply could be misread:
#   * The two verdict values are MATCH and MISMATCH, not "correct"/"incorrect", so
#     neither contains the other and no substring test can confuse them.
#   * The verdict is demanded on its own final line behind a fixed VERDICT: label, so it
#     can be located rather than inferred.
#   * The judge is told what to do when it is unsure, so hedging has a defined landing
#     place instead of producing prose the parser has to interpret.
#   * Reasoning is allowed but must come first, so a chatty judge cannot bury the
#     verdict mid-sentence.
GRADER_TEMPLATE = """You are grading whether a predicted answer means the same thing as the labeled answer.

Question: {question}

Labeled Answer: {correct_answer}

Predicted Answer: {response}

Decide whether the predicted answer conveys the same answer as the labeled answer. Differences in wording, formatting, capitalization, or extra explanation do not matter. A predicted answer that is incomplete, hedged between several options, or contradicts the labeled answer does NOT match. If the predicted answer omits information the question explicitly asks for, it does NOT match.

First give one short sentence of reasoning. Then, on the final line and nothing else on that line, write exactly one of:

VERDICT: MATCH
VERDICT: MISMATCH

If you cannot tell, write VERDICT: MISMATCH."""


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
    }


_VERDICT = re.compile(r"^\s*VERDICT:\s*(MATCH|MISMATCH)\s*$", re.MULTILINE)


def parse(judge_response) -> bool:
    """True only for an explicit VERDICT: MATCH line. Anything else is False.

    Fails closed on purpose. A reply with no parseable verdict is a grading failure, and
    counting it as correct is how the plain equivalence parser inflates a score; counting
    it as incorrect at worst understates, and shows up as judge disagreement rather than
    as a silently better number. The LAST verdict line wins, so a judge that restates
    itself does not get graded on its first draft.
    """
    if not isinstance(judge_response, str):
        return False
    matches = _VERDICT.findall(judge_response)
    return bool(matches) and matches[-1] == "MATCH"
