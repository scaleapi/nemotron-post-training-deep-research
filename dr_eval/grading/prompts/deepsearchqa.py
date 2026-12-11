"""DeepSearchQA's official autorater.

Free-form JSON, no strict response format: "Correctness Details" has dynamic keys the
judge invents from the gold answer. score() computes the benchmark's primary metric,
set-based precision/recall/F1; parse() reduces it to the boolean Fully-Correct rate so
pass@1 stays comparable with the other benchmarks.

Reproduced verbatim from the benchmark paper's Appendix A, which warns that a
different rater or prompt causes statistically significant deviation:
https://storage.googleapis.com/deepmind-media/DeepSearchQA/DeepSearchQA_benchmark_paper.pdf"""

from __future__ import annotations

import re
import json as json_module

# Port of the original harness.
MODE = "deepsearchqa"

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


def _payload_dict(judge_response):
    """A judge payload as a dict, whether it arrived as one or as the JSON TEXT of one.

    Shared by the envelope reader and ``_placeholder_category`` on purpose. Only the envelope
    reader used to accept text, so the same placeholder content classified two different ways
    depending on a rendering detail -- and once ``score()`` takes the gold, the two ways are
    0.000 and 1.000, not two names for one 0.000: a placeholder rendered as text parses as a
    valid judgement with empty ``Correctness Details``, so it skips the unreadable branch, meets
    the gold test, and an empty gold awards full credit to a rollout that never answered.

    Measured on the three 2026-08-21 DeepSearchQA artifacts, placeholders are stored as dicts
    (30 / 30 / 7 rows) and real judge replies as text, so nothing moves today. This is here so
    that a caller which stringifies a row -- a re-grade, a retry stashing the original reply --
    cannot turn a 0.000 into a 1.000 by doing so.
    """
    if isinstance(judge_response, dict):
        return judge_response
    if not isinstance(judge_response, str) or not judge_response.strip():
        return None
    text = judge_response.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    # The prompt's own example uses trailing commas; be lenient if the judge echoes them.
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    try:
        obj = json_module.loads(text)
    except (json_module.JSONDecodeError, TypeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _deepsearchqa_envelope(judge_response):
    """The ``Answer Correctness`` mapping out of a judge response, or ``None``.

    Split out of ``_parse_deepsearchqa_output`` so that a caller can read the
    ``Explanation`` field without re-implementing the fence stripping and trailing-comma
    leniency in ``_payload_dict``. Deciding whether a payload is a *judgement* stays in that
    function; this one only finds the envelope.
    """
    obj = _payload_dict(judge_response)
    if obj is None:
        return None
    ac = obj.get("Answer Correctness")
    return ac if isinstance(ac, dict) else None


# Distinguishes "the caller could not tell us the gold answer" from "the gold answer is
# empty". Those mean opposite things at total_gt == 0 and a plain None conflates them:
# a DeepSearchQA gold really can denote the empty set, so None is a legitimate VALUE here.
_GOLD_NOT_GIVEN = object()

# What a DeepSearchQA gold looks like when the correct answer is the empty set. The official
# file spells it "None": rows 110, 132, 707 and 892 of DSQA-full.csv, all answer_type "Set
# Answer", and the file has no blank answer anywhere. Our own dumps built before
# create_deepsearchqa_dataset.py stopped NA-converting that string hold null instead, because
# "None" is one of pandas' default NA strings.
#
# BOTH spellings have to read as "the empty set", or the loader fix and this branch cancel:
# key this on blankness alone and a corpus built by the FIXED loader arrives carrying "None",
# which is not blank, so every one of these rows reclassifies as judge_dropped_gold and scores
# 0.000 again -- the exact bug the loader fix removes, reintroduced one layer down.
# `nan` is here because a gold that arrived through pandas as a float NaN stringifies to it;
# the bracket forms because an empty answer SET is a plausible way to serialise one.
_EMPTY_SET_GOLD = frozenset(
    {"", "none", "n/a", "na", "null", "nan", "[]", "{}", "()"}
)


def _gold_is_empty_set(gt_answer) -> bool:
    """True when the gold answer SAYS the correct answer set is empty.

    `None` is the only value coerced to the empty string. NOT `or ""`, which would also
    coerce every FALSY gold: an integer 0 is a legitimate answer, and reading it as an empty
    gold would score a row 1.000 for a model that submitted nothing.
    """
    text = "" if gt_answer is None else str(gt_answer)
    return text.strip().strip(".").lower() in _EMPTY_SET_GOLD


def _zero_gold_reason(judge_response, gt_answer):
    """Which of six things a ``total_gt == 0`` verdict is.

    ``no_answer``           our placeholder: the rollout emitted nothing, so no judge call
    ``judge_error``         our placeholder: the judge request failed
    ``not_graded``          our placeholder: there were no response_messages to grade
    ``empty_gold``          a real verdict, and the question's gold answer denotes the
                            empty set -- spelled "None" in the official file, or null in a
                            dump built before the loader stopped NA-converting that string
    ``judge_dropped_gold``  a real verdict that lost the gold items it was given
    ``parse_error``         the caller did not pass the gold, so the last two are
                            indistinguishable and the historical reading is kept

    The first three come from ``_placeholder_category``, which reads the mark our harness
    wrote. The gold is what separates the last three, and it is the ONLY thing that can:
    an empty ``Correctness Details`` is the same payload whether the correct answer set was
    empty or the judge dropped a gold it was handed.
    """
    placeholder = _placeholder_category(judge_response)
    if placeholder != "parse_error":
        return placeholder
    if gt_answer is _GOLD_NOT_GIVEN:
        return "parse_error"
    return "empty_gold" if _gold_is_empty_set(gt_answer) else "judge_dropped_gold"


def _parse_deepsearchqa_output(judge_response):
    """Extract ``(correctness_details: dict, excessive: list)`` from a DeepSearchQA
    judge response, or ``None`` if it isn't a DeepSearchQA judgement.

    Accepts either the raw judge text (possibly wrapped in a ```json fence, with the
    prompt's own trailing-comma style) or an already-parsed dict (skipped/error rows).
    Returns ``None`` when the ``Answer Correctness`` envelope is absent so callers can
    tell a genuine grade from an unrelated payload.

    INVARIANT: BOTH envelope fields must be present and of the right type, or this is not
    a judgement. The template requires both and spells out the empty case -- "Return an
    empty list when there's no excessive answers in the response" -- so an omitted or
    wrong-typed ``Excessive Answers`` is a malformed reply, never an assertion that there
    was no excess. Substituting an empty list for it made excess 0, which drove precision
    to 1.0 and turned an all-True ``Correctness Details`` map into ``fully_correct`` with
    F1 1.0: a perfect score awarded for a reply that asserted nothing.

    Refusing scores the row 0 rather than 1, so it errs low where the old behaviour erred
    high. That is the right direction for a metric nobody can reproduce from the artifact
    otherwise, but it is not free: a refused row surfaces as the ``parse_error`` category
    in the report's category breakdown, which is recomputed from the stored judge text,
    and it is NOT a judge error, so a resume treats it as graded and will not re-ask the
    judge. A run showing an unexpected ``parse_error`` rate wants the judge re-queried, not
    the number taken at face value.
    """
    ac = _deepsearchqa_envelope(judge_response)
    if ac is None:
        return None
    details = ac.get("Correctness Details")
    excess = ac.get("Excessive Answers")
    if not isinstance(details, dict) or not isinstance(excess, list):
        return None
    # score() reads these positionally, so a wrong-typed member still grades: a non-boolean
    # fails `v is True` and counts as a MISS, a non-string still has len() and counts as an
    # EXCESS. isinstance and not truthiness -- a judge answering in prose emits 1 and 0.
    if not all(isinstance(v, bool) for v in details.values()):
        return None
    if not all(isinstance(e, str) for e in excess):
        return None
    return details, excess


# Written by dr_eval.grading.grade into a row's eval_output INSTEAD of a judge reply, for the
# cases where no judge reply exists. Duplicated here rather than imported, so this module stays
# a leaf. The spellings must match grade.py, or these rows merge into parse_error.
_NO_ANSWER_MARK = "Scored incorrect without a judge call"
_JUDGE_ERROR_MARK = "Skipped grading because the judge request failed"
_SKIPPED_MARK = "Skipped grading because response_messages was missing or empty"


def _placeholder_category(judge_response) -> str:
    """Which non-judgement this payload is, or 'parse_error' if it is a real parse failure.

    Reads the payload in BOTH shapes on purpose: the nested Answer Correctness shape and the
    flat rationale shape. Both must classify the same, because a rendering detail must not
    decide what the category breakdown says.

    Through ``_payload_dict``, so a placeholder is recognised whether it arrives as a dict or
    as its own JSON text. Same reason: a rendering detail must not decide a score.
    """
    obj = _payload_dict(judge_response)
    if obj is None:
        return "parse_error"
    texts = [obj.get("rationale", ""), obj.get("reasoning", "")]
    ac = obj.get("Answer Correctness")
    if isinstance(ac, dict):
        texts.append(ac.get("Explanation", ""))
    blob = " ".join(str(t) for t in texts)
    if _NO_ANSWER_MARK in blob:
        return "no_answer"
    if _JUDGE_ERROR_MARK in blob:
        return "judge_error"
    if _SKIPPED_MARK in blob:
        return "not_graded"
    return "parse_error"


def score(judge_response, gt_answer=_GOLD_NOT_GIVEN) -> dict:
    """Compute DeepSearchQA set-based precision/recall/F1 + category from a judgement.

    Official metric (paper §3): with submitted set S and ground-truth set G,
      correct   = #(Correctness Details values that are True)   (= |S ∩ G|)
      total_gt  = len(Correctness Details)                      (= |G|)
      excess    = len(Excessive Answers)                        (= |S \\ G|)
      P = correct / (correct + excess),  R = correct / total_gt,  F1 = 2PR/(P+R).
    Single-Answer prompts have total_gt == 1, so F1 collapses to exact match (1.0/0.0).

    Categories: fully_correct (S == G), fully_incorrect (S ∩ G == ∅),
    correct_with_extraneous (R == 1 but excess > 0), partially_correct (else).
    Unparseable / non-DeepSearchQA payloads score 0. Their CATEGORY separates the reasons,
    because they are not one thing and the difference is what a reader acts on:
    ``no_answer`` (the rollout emitted nothing, so no judge call was made), ``judge_error``
    (the judge request failed and the row wants re-grading), ``not_graded`` (no
    response_messages to grade), ``empty_gold`` (parsed, but the gold set is empty) and
    ``parse_error`` (a real judge reply that could not be read). ``empty_gold`` on a question
    whose gold IS empty means the judge skipped the ``{"None": true}`` convention, which
    ``is_unusable`` reports so the caller can re-ask rather than keep the 0.0. Every one of them still
    scores 0.0 -- this changes no number, only what the number is attributed to.
    """
    parsed = _parse_deepsearchqa_output(judge_response)
    if parsed is None:
        # Same numbers as before -- a row with no readable judgement is 0.0 either way, and this
        # deliberately moves NO score. Only the LABEL changes, so that parse_error means what its
        # docstring says and the rate is usable as a judge-health signal again.
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "category": _placeholder_category(judge_response),
            "is_correct": False,
        }
    details, excess = parsed
    total_gt = len(details)
    correct = sum(1 for v in details.values() if v is True)
    n_excess = len(excess)
    submitted = correct + n_excess
    precision = correct / submitted if submitted else 0.0
    recall = correct / total_gt if total_gt else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    if total_gt == 0:
        reason = _zero_gold_reason(judge_response, gt_answer)
        if reason == "empty_gold":
            # |G| == 0 means the correct submission is the empty set, which is a real
            # DeepSearchQA answer -- "None" -- and not a broken verdict. Recall is 1: there
            # was nothing to find and nothing was missed. Precision is 1 only if the model
            # also submitted nothing, and the excessive-answers list is exactly the record
            # of whether it did.
            #
            # Without this branch the SAME correct answer scored 1.000 or 0.000 depending
            # on whether the judge happened to write {"None": true} or {}, which are two
            # renderings of one verdict.
            #
            # Measured on the 2026-08-21 DeepSearchQA wave, over the four questions whose
            # official gold is "None" (rows 110, 132, 707, 892) and their 3 samples each.
            # The judge rendered the gold as an item on 9 of 12 samples, which already
            # scored 1.000; only the {} rendering is mis-scored, and only when nothing
            # excessive was submitted. On q892 two samples answered "Ranella olearium" and
            # are correctly 0.000 because excess > 0.
            clean = not n_excess
            return {
                "precision": 1.0 if clean else 0.0,
                "recall": 1.0,
                "f1": 1.0 if clean else 0.0,
                "category": "fully_correct" if clean else "fully_incorrect",
                "is_correct": clean,
            }
        # Everything else here still scores 0.000. Only the NAME changes, and the name is
        # what a reader acts on: `no_answer`, `judge_error` and `not_graded` are placeholders
        # our own harness wrote and no judge ever saw, so there is nothing to re-ask;
        # `judge_dropped_gold` is a real verdict that lost the gold it was given, which is the
        # one case `is_unusable` reports so the caller re-queries it. `parse_error` is kept
        # for a caller that cannot supply the gold, so such a caller reads what it read before.
        category = reason
    elif correct == 0:
        category = "fully_incorrect"
    elif correct == total_gt and n_excess == 0:
        category = "fully_correct"
    elif correct == total_gt and n_excess > 0:
        category = "correct_with_extraneous"
    else:
        category = "partially_correct"

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "category": category,
        "is_correct": category == "fully_correct",
    }


def is_unusable(judge_response, correct_answer) -> bool:
    """True when a real judge reply is a well-formed judgement that cannot be scored.

    ONE case: the judge was handed a gold answer that names at least one item, returned a
    reply that parses, and listed no gold items in it. `total_gt` is then 0, which deletes
    the F1 recall denominator and scores the row 0.0 with no signal that anything went
    wrong. Nothing in the reply says what the judge meant, so the row wants re-asking rather
    than persisting: ``score()`` names it ``judge_dropped_gold`` for exactly this purpose.

    NOT the empty-set gold, which is the case this hook was originally written for. Four of
    the 900 official questions answer with the literal string "None", and for those an empty
    ``Correctness Details`` is the CORRECT verdict, not a malfunction: recall is 1 with
    nothing to find, so ``score()`` returns 1.000 when nothing excessive was submitted.
    Reporting it here would swap a correct row for the judge-error placeholder and drop it
    out of the denominator, which is the worse of the two errors. ``_gold_is_empty_set`` is
    the single predicate that decides this, shared with ``_zero_gold_reason`` so the two
    cannot disagree about which spelling means "empty".

    Distinct from the three other things it could be confused with:

    * a verdict of WRONG -- that has gold items, all False;
    * an unreadable reply (``parse_error``) -- that never parsed, and is already retried by
      the caller's own path for a reply it cannot use;
    * a placeholder written INSTEAD of a judge call (``no_answer`` / ``judge_error`` /
      ``not_graded``) -- those also carry no gold items, and are excluded because
      ``_zero_gold_reason`` labels them by the mark our harness wrote.

    Measured 0 rows across all three 2026-08-21 artifacts, so this moves no number today. It
    is a judge-health guard, and the count is the thing to watch: a rate above 0 means the
    judge is dropping gold it was given.
    """
    # Through score(), not _zero_gold_reason directly: score() is what establishes that the
    # reply PARSED and that total_gt is 0 before any reason is consulted. Asking the reason
    # on its own would label an unreadable reply `judge_dropped_gold` whenever a real gold
    # was supplied, which is the parse_error case this docstring excludes.
    return score(judge_response, correct_answer)["category"] == "judge_dropped_gold"


#: grade.py passes the gold to parse() for this module (see prompts.parse).
PARSE_TAKES_GOLD = True


def parse(judge_response, correct_answer=_GOLD_NOT_GIVEN) -> bool:
    """Boolean Fully-Correct (S == G): every GT item found and no excessive answers.

    Feeds the existing boolean ``is_correct`` column (so pass@1 == Fully-Correct rate);
    the continuous F1 — the benchmark's primary metric — comes from score_deepsearchqa().
    Takes the gold so that a question whose gold is the empty set ("None") gets the same
    verdict here as in the Mean-F1 path, which also passes the gold to score(). The internal
    grader called score() without the gold here; Mean-F1 does not change.
    """
    return score(judge_response, correct_answer)["is_correct"]
