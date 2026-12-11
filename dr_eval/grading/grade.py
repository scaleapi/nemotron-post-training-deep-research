"""Grade rollout rows the way the internal `internal` grader profile graded the Table 2 RL row.

Per row:
  1. extract the answer from the trajectory (extraction.pred_answer_for);
  2. a row with no trajectory, or with an empty answer, gets a placeholder verdict and NO judge
     call (the judge would otherwise copy the gold into its own extraction and score it);
  3. every other row gets one judge request: the benchmark's prompt, judge model and sampling;
  4. the reply is parsed into is_correct; a DeepSearchQA reply that dropped every gold item is
     asked again; a request that keeps failing leaves a judge-error placeholder (ungraded, and
     left out of every metric);
  5. the canary check: a trajectory that contains the benchmark's canary string read a copy of
     the benchmark, so the row is marked incorrect (is_correct_pre_canary keeps the verdict).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional

from . import prompts
from .extraction import pred_answer_for
from .judge import JudgeCredentialError, JudgeEndpoint, JudgeReply, _num_env, ajudge
from .profile import GraderSpec, resolve

logger = logging.getLogger(__name__)

# Port of the original harness placeholder marks.
_JUDGE_ERROR_MARK = "Skipped grading because the judge request failed"
_NO_ANSWER_MARK = "Scored incorrect without a judge call"
_NO_ANSWER_REASON = (
    f"{_NO_ANSWER_MARK}: the rollout emitted no answer, so the extracted answer was empty. "
    "The judge is given the extracted answer and the correct answer in one prompt, so an "
    "empty extraction leaves it nothing to grade -- and it was observed filling its own "
    "extraction from the correct answer and scoring that copy correct."
)
_SKIPPED_REASON = "Skipped grading because response_messages was missing or empty."
_JUDGE_ERROR_REASON = "Skipped grading because the judge request failed."

# Port of the original harness's _JUDGE_RETRY_ATTEMPTS / _JUDGE_RETRY_BACKOFF_SECONDS at
# the evaluated commit: a failed row is sent again after 15 s, then 30 s.
_JUDGE_RETRY_ATTEMPTS = 3
_JUDGE_RETRY_BACKOFF_SECONDS = 15.0


def _is_deepsearchqa_mode(mode: str) -> bool:
    """Port of the original harness's _is_deepsearchqa_mode."""
    candidate = (mode or "").strip().lower()
    return candidate == "deepsearchqa" or candidate.startswith(("deepsearchqa_", "deepsearchqa-"))


def placeholders(mode: str) -> Dict[str, dict]:
    """The three non-judgement eval_output payloads for `mode`: skipped (no trajectory),
    judge_error (the request failed), no_answer (empty extracted answer).

    Port of the payload selection in the original harness's grade_dataframe.
    """
    if _is_deepsearchqa_mode(mode):

        def env(text):
            return {
                "Answer Correctness": {
                    "Explanation": text,
                    "Correctness Details": {},
                    "Excessive Answers": [],
                }
            }

        return {
            "skipped": env(_SKIPPED_REASON),
            "judge_error": env(_JUDGE_ERROR_REASON),
            "no_answer": env(_NO_ANSWER_REASON),
        }
    if mode == "hle":

        def hle(text):
            return {
                "extracted_final_answer": "None",
                "reasoning": text,
                "correct": "no",
                "confidence": 0,
            }

        return {
            "skipped": hle(_SKIPPED_REASON),
            "judge_error": hle(_JUDGE_ERROR_REASON),
            "no_answer": hle(_NO_ANSWER_REASON),
        }
    return {
        "skipped": {"rationale": _SKIPPED_REASON, "correct": False},
        "judge_error": {"rationale": _JUDGE_ERROR_REASON, "correct": False},
        "no_answer": {"rationale": _NO_ANSWER_REASON, "correct": False},
    }


# Port of the original harness's _is_judge_error.
def is_judge_error(eval_output) -> bool:
    """True when a graded row carries the judge-request-failed placeholder (ungraded)."""
    if not isinstance(eval_output, dict):
        return False
    texts = [eval_output.get("reasoning", ""), eval_output.get("rationale", "")]
    ac = eval_output.get("Answer Correctness")
    if isinstance(ac, dict):
        texts.append(ac.get("Explanation", ""))
    return any(_JUDGE_ERROR_MARK in str(t) for t in texts)


def build_judge_request(
    spec: GraderSpec, question: str, pred_answer: str, gold: Any, answer_type: Any = ""
) -> Dict[str, Any]:
    """The judge request for one row: model, messages, response format and sampling.

    Port of the original harness's build_grader_input and the `_build_input` closure of
    grade_dataframe. `question` is the dataset question, `gold` the reference
    answer as the dataset stores it (it is formatted into the prompt with str.format, so a
    non-string gold reads as its str()), `answer_type` the DeepSearchQA prompt type.
    """
    payload = prompts.build(
        spec.mode,
        question,
        gold,
        pred_answer,
        context_document="",
        user_request="",
        prompt_type=answer_type,
    )
    if spec.sampling:
        payload.update(spec.sampling)
    return {"model": spec.judge, **payload}


def _trajectory_valid(trajectory) -> bool:
    return isinstance(trajectory, list) and len(trajectory) > 0


# Port of the original harness's flag_canary_contamination (the verdict part).
def canary_contaminated(row: dict) -> bool:
    """True when the row's canary string appears in its serialised trajectory."""
    canary = row.get("canary")
    if not canary:
        return False
    return canary in json.dumps(row.get("trajectory", []))


AcompletionFn = Callable[..., Awaitable[Any]]


async def agrade_rows(
    rows: List[dict],
    benchmark: str,
    *,
    endpoint: Optional[JudgeEndpoint] = None,
    max_concurrent: Optional[int] = None,
    acompletion: Optional[AcompletionFn] = None,
    on_reply: Optional[Callable[[int, Dict[str, Any], JudgeReply], None]] = None,
    retry_backoff_seconds: float = _JUDGE_RETRY_BACKOFF_SECONDS,
) -> List[dict]:
    """Grade `rows` (see README.md for the row format). Returns new dicts, input order kept.

    `on_reply(index, request, reply)` is called for every judge reply (for cost accounting).
    """
    spec = resolve(benchmark)
    endpoint = endpoint or JudgeEndpoint()
    if max_concurrent is None:
        max_concurrent = _num_env("DR_GRADE_MAX_CONCURRENT", 50)
    holders = placeholders(spec.mode)
    stamp = spec.stamp()

    out: List[dict] = []
    for row in rows:
        g = dict(row)
        for key, value in stamp.items():
            g[key] = dict(value) if isinstance(value, dict) else value
        valid = _trajectory_valid(row.get("trajectory"))
        g["pred_answer"] = pred_answer_for(row["trajectory"]) if valid else ""
        g["eval_output"] = dict(holders["skipped"])
        g["is_correct"] = False
        g["judge_failed"] = False
        g["is_correct_pre_canary"] = False
        g["_valid"] = valid
        out.append(g)

    # A row that ran but produced no answer is scored incorrect with NO judge call.
    todo: List[int] = []
    for i, g in enumerate(out):
        if not g["_valid"]:
            continue
        if not str(g["pred_answer"]).strip():
            g["eval_output"] = json.loads(json.dumps(holders["no_answer"]))
            continue
        todo.append(i)

    requests = {
        i: build_judge_request(
            spec,
            out[i]["question"],
            out[i]["pred_answer"],
            out[i].get("answer", ""),
            out[i].get("answer_type", ""),
        )
        for i in todo
    }
    golds = {i: out[i].get("answer", "") for i in todo}

    sem = asyncio.Semaphore(max_concurrent)

    async def one(i: int) -> bool:
        """Judge row i and write its verdict. Returns True when the row failed."""
        async with sem:
            try:
                reply = await ajudge(requests[i], endpoint, acompletion)
            except JudgeCredentialError:
                raise
            except Exception as exc:  # noqa: BLE001  (a failed request is a judge error)
                logger.warning("row %s: judge request failed: %s", out[i].get("id"), type(exc).__name__)
                reply = None
        g = out[i]
        if reply is None:
            g["eval_output"] = dict(holders["judge_error"])
            g["is_correct"] = False
            g["judge_failed"] = True
            g["is_correct_pre_canary"] = False
            return True
        if on_reply is not None:
            on_reply(i, requests[i], reply)
        eval_output = reply.content
        # The row's gold, as metrics.summarize reads it (row "answer"), for a parser that uses it.
        gold = (g["answer"],) if "answer" in g else ()
        is_correct = prompts.parse(spec.mode, eval_output, *gold)
        failed = False
        if prompts.is_unusable(spec.mode, eval_output, golds[i]):
            unusable = eval_output
            eval_output = dict(holders["judge_error"])
            eval_output["unusable_judgement"] = unusable
            is_correct = False
            failed = True
        g["eval_output"] = eval_output
        g["is_correct"] = is_correct
        g["judge_failed"] = failed
        g["is_correct_pre_canary"] = is_correct
        return failed

    pending = list(todo)
    delay = retry_backoff_seconds
    for attempt in range(1, _JUDGE_RETRY_ATTEMPTS + 1):
        flags = await asyncio.gather(*(one(i) for i in pending))
        pending = [i for i, failed in zip(pending, flags) if failed]
        if not pending or attempt == _JUDGE_RETRY_ATTEMPTS:
            break
        logger.warning(
            "%d judge request(s) failed; retrying in %.0fs (attempt %d of %d)",
            len(pending), delay, attempt + 1, _JUDGE_RETRY_ATTEMPTS,
        )
        await asyncio.sleep(delay)
        delay *= 2
    if pending:
        logger.warning(
            "%d row(s) could not be graded after %d attempts; they are recorded as ungraded",
            len(pending), _JUDGE_RETRY_ATTEMPTS,
        )

    for g in out:
        g.pop("_valid", None)
        g["contaminated"] = canary_contaminated(g)
        g["contamination_checked"] = bool(g.get("canary"))
        if g["contaminated"]:
            g["is_correct"] = False
    return out


def grade_rows(rows: List[dict], benchmark: str, **kwargs) -> List[dict]:
    """Blocking wrapper around agrade_rows."""
    return asyncio.run(agrade_rows(rows, benchmark, **kwargs))


__all__ = [
    "agrade_rows",
    "build_judge_request",
    "canary_contaminated",
    "grade_rows",
    "is_judge_error",
    "placeholders",
]
