"""DeepSearchQA's autorater, with the Excessive Answers instruction clarified.

WHY THIS EXISTS
    The verbatim rubric (see deepsearchqa.py) asks the judge for a list of "excessive
    answers": answers the response gives that are not in the gold list. Judges read that
    broadly and list any entity the response mentions, including the reasoning that
    supports the answer. Because a row is Fully-Correct only when every gold item is found
    AND the excess list is empty, such a row scores incorrect even though the judge has
    just agreed the answer is complete.

    Measured over 2,730 answered rows on 2026-08-06: four rows score
    `correct_with_extraneous` this way. What the judge called excessive was quoted
    testimonial text; a candidate state the response was choosing between; three first
    names; and two intermediate reasoning entities. None asserts a competing answer.

    The clarification cannot go in the verbatim module. The benchmark paper reproduces that
    rubric in Appendix A and warns that a different rater or prompt causes statistically
    significant deviation, so the published protocol has to stay byte-identical. This is
    the same split the equivalence graders already use: a faithful module for reproducing
    a published number, and a clarified sibling for measuring our own models, with the
    deviation recorded on every graded row.

    ONLY the Excessive Answers bullet differs, and only its excess half. The output
    envelope, the Correctness Details contract and the scoring arithmetic are shared with
    the verbatim module by import, so the two cannot disagree about what a given judge
    reply means.

WHAT WAS TRIED AND REMOVED
    A second clause told the judge to count a gold item as found when the response split it
    into two parts or merged two into one phrase. It was aimed at one row where gold read
    "operating grants and contributions" and the response listed the two separately.
    Re-grading all 514 rows with it in place corrected 10 and broke none, but 5 of the 10
    moved by RECALL rather than excess, with no excessive answers involved at either end:
    three rows went from recall 0.00 to 1.00, and one accepted a candidate list in which a
    party was misattributed. A clause meant to forgive punctuation was being read as licence
    to match loosely. It is removed: this module now changes what counts as an EXCESSIVE
    answer and nothing else."""

from __future__ import annotations

# Port of the original harness.
MODE = "deepsearchqa_prose_tolerant"

GRADER_TEMPLATE = """Your task is to evaluate whether a given "AI Response" for a specific "User Prompt" arrived at the correct answer.

**Answer Correctness Task**

*   **Purpose:** Assess whether the AI response provides the correct answer(s) based on the provided "Correct Answer" and "Prompt Type".
*   **Process:**
    *   Identify the "Prompt Type": "<prompt_type>".
    *   Refer to the "Correct Answer": "<answer>".
    *   Based on the "Prompt Type", determine if the "AI Response" contains the expected answer(s).
        *   **'Single Answer'**: Check if the response provides the answer that addresses the user's question. It does not have to match the exact wording of the provided answer.
        *   **'Set Answer'**: Check if the response includes *each* item from the provided ground truth answers. The order might not matter unless specified otherwise. The response might include more answers than the list. Determine the correctness *only* based on the list first and then check if the response includes answers not in the list.
    *   **Explanation:** Provide a brief explanation justifying your assessment of answer correctness, referencing specific parts of the AI response and the correct answer.
    *   **Correctness Details:** Provide a dictionary, one key for each expected answer part, and value is a boolean indicating whether each expected answer part was found.
        *   For 'Set Answer', this will be a list of attributes, one for each item/part in the "Correct Answer". Each key will be a string indicating the expected answer part, and the value will be a boolean indicating whether that part was found in the response.
    *   **Excessive Answers:** Provide a list of strings, each indicating an excessive answer part. If the response provides answers that are **not** in the "Correct Answer" list, add these answers as excessive answers. Return an empty list when there's no excessive answers in the response.
        *   An excessive answer is an ADDITIONAL ANSWER the response asserts, not any entity the response happens to mention. Do NOT list as excessive: reasoning or explanation supporting the answer, quoted source material, candidates the response considered and rejected, intermediate steps, or restatements of the question. If the response names the correct answer and explains how it got there, the explanation is not an excessive answer.


**Output Format:**

Your evaluation *must* be structured as a nested JSON dictionary with the following top-level keys: `"Answer Correctness"`. Please return NULL if any of "Prompt", "AI Response" or "Correct Answer" is empty.
The value for `"Answer Correctness"` should be a dictionary containing `"Explanation"` (a string), `"Correctness Details"` (a dictionary where each key is the expected correct answer, and the value is a boolean indicating whether the response contains the correct answer), and `"Excessive Answers"` (a list of strings indicating the excessive answers).

Make sure you return a valid JSON string. Pay special attention to quotes, commas and special characters in the JSON string. Make sure to escape all special characters and quotes in the JSON string.

**Example (Partial):**

```json
{{
  "Answer Correctness": {{
    "Explanation": "The response correctly identified Belgium and France but also includes an excessive answer, Italy.",
    "Correctness Details": {{
      "Belgium": true,
      "France": true
    }},
    "Excessive Answers": [ "Italy" ]
  }}
}}
```

**Now, proceed with the evaluation using the provided User Prompt, AI Response, and Correct Answer.**

User Prompt (Wrapped in <prompt> and </prompt>):
<prompt>
{prompt}
</prompt>
--------------------
**  Correct Answer (Wrapped in <answer> and </answer>):
Prompt Type: {prompt_type}
<answer>
{answer}
</answer>
--------------------
AI assistant response (Wrapped in <response> and </response>):
<response>
{response}
</response>


--------------------
Rating:"""


def build(
    question: str, correct_answer: str, response: str, prompt_type: str = "", **_extra
) -> dict:
    """The judge request body for one sample. prompt_type steers the set-vs-single rubric."""
    return {
        "messages": [
            {
                "role": "user",
                "content": GRADER_TEMPLATE.format(
                    prompt=question,
                    prompt_type=prompt_type,
                    answer=correct_answer,
                    response=response,
                ),
            }
        ],
    }


# Scoring is NOT reimplemented here. The clarified rubric asks for the same envelope, so
# the same arithmetic decides what a reply means; a second copy would be free to drift from
# the metric the benchmark defines. A test asserts the two modules agree on a reply.
from .deepsearchqa import (  # noqa: E402  (deliberate: re-export, not a helper import)
    _parse_deepsearchqa_output,
    is_unusable,
    score,
    parse,
)

__all__ = ["MODE", "GRADER_TEMPLATE", "build", "score", "parse", "is_unusable"]
