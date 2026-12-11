"""Benchmark metrics over graded rows: pass@1, avg@k, pass@k and DeepSearchQA Mean-F1.

Port of the original harness's analyze_eval_file (the correctness
metrics only), without pandas.

* A row whose eval_output is the judge-error placeholder is UNGRADED: it is left out of every
  correctness metric, and avg@k / pass@k are not reported while any row is ungraded.
* The question id and the sample index come from the row id `<qid>__k<n>`.
* pass@1 is the accuracy of the first sample (`__k0`) of each question.
* avg@k is the mean of the k per-sample accuracies (each `__k<n>` set is one full run).
* pass@k is "any of the first k samples is correct", and pass@k (unbiased) is the
  Chen et al. (2021) estimator.
* DeepSearchQA Mean-F1 is the set F1 of each graded row, averaged per question, then over
  questions.
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

from .grade import is_judge_error
from .prompts.deepsearchqa import _GOLD_NOT_GIVEN, score as score_deepsearchqa

_ID_RE = re.compile(r"^(?P<qid>.*)__k(?P<k>\d+)$")

# Port of the original harness's _F1_HEADLINE_CATEGORIES and the unscored ones.
DSQA_CATEGORIES = (
    "fully_correct",
    "partially_correct",
    "correct_with_extraneous",
    "fully_incorrect",
    "parse_error",
    "no_answer",
    "judge_error",
    "not_graded",
    "judge_dropped_gold",
    "empty_gold",
)


def split_id(row_id: Any) -> Tuple[Any, Optional[int]]:
    """`<qid>__k<n>` -> (qid, n). Any other id -> (id, None)."""
    m = _ID_RE.match(str(row_id))
    if not m:
        return row_id, None
    return m.group("qid"), int(m.group("k"))


# Port of the original harness's unbiased_pass_at_k.
def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. (2021) unbiased pass@k estimator: 1 - C(n-c, k)/C(n, k)."""
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def _mean(xs: List[float]) -> float:
    return math.fsum(xs) / len(xs)


def _correct(row: dict) -> bool:
    v = row.get("is_correct")
    if v is None or (isinstance(v, float) and v != v):
        return False
    return bool(v)


def summarize(rows: List[dict], benchmark: str) -> Dict[str, Any]:
    """Correctness metrics for one benchmark's graded rows."""
    n = len(rows)
    ids = [split_id(r.get("id")) for r in rows]
    qids = [q for q, _ in ids]
    sidx = [s for _, s in ids]
    correct = [_correct(r) for r in rows]
    graded = [not is_judge_error(r.get("eval_output")) for r in rows]
    n_graded = sum(graded)
    n_judge_errors = n - n_graded
    gidx = [i for i in range(n) if graded[i]]

    # pass@1: first sample per question, over graded rows.
    accuracy: Optional[float] = None
    if n_graded:
        g_sidx = [sidx[i] for i in gidx]
        if all(s is not None for s in g_sidx) and any(s == 0 for s in g_sidx):
            accuracy = _mean([float(correct[i]) for i in gidx if sidx[i] == 0])
        else:
            accuracy = _mean([float(correct[i]) for i in gidx])

    # k, question count and raggedness come from ALL rows.
    counts: Dict[Any, int] = {}
    for q in qids:
        counts[q] = counts.get(q, 0) + 1
    n_questions = len(counts)
    k = min(counts.values()) if counts else 1
    n_ragged = sum(1 for c in counts.values() if c != max(counts.values())) if counts else 0

    avg_at_k = avg_at_k_std = pass_at_k = pass_at_k_unbiased = None
    split_accs: Optional[List[float]] = None
    if k >= 2 and not n_judge_errors:
        all_sidx = all(s is not None for s in sidx)
        order = sorted(range(n), key=lambda i: sidx[i]) if all_sidx else list(range(n))
        per_q: Dict[Any, List[bool]] = {}
        for i in order:
            per_q.setdefault(qids[i], []).append(correct[i])
        per_q = {q: xs[:k] for q, xs in per_q.items()}
        per_q_mean = [sum(xs) / len(xs) for xs in per_q.values()]
        avg_at_k = _mean(per_q_mean)
        pass_at_k = _mean([float(any(xs)) for xs in per_q.values()])
        full: Dict[Any, List[int]] = {}
        for q, c in zip(qids, correct):
            t = full.setdefault(q, [0, 0])
            t[0] += 1
            t[1] += int(c)
        pass_at_k_unbiased = _mean([unbiased_pass_at_k(t[0], t[1], k) for t in full.values()])
        if all_sidx:
            # The j-th sample of every question, over the same first k samples (in sample-index
            # order) that avg@k and pass@k use. When every question has k samples this is the
            # accuracy per sample index; when some have more, the extra samples stay out.
            split_accs = [_mean([float(xs[j]) for xs in per_q.values()]) for j in range(k)]
            if len(split_accs) > 1:
                avg_at_k = _mean(split_accs)
                avg_at_k_std = statistics.stdev(split_accs)

    result: Dict[str, Any] = {
        "benchmark": benchmark,
        "n": n,
        "n_graded": n_graded,
        "n_judge_errors": n_judge_errors,
        "n_questions": n_questions,
        "k": k,
        "n_ragged_ids": n_ragged,
        "pass_at_1": accuracy,
        "avg_at_k": avg_at_k,
        "avg_at_k_std": avg_at_k_std,
        "split_accs": split_accs,
        "pass_at_k": pass_at_k,
        "pass_at_k_unbiased": pass_at_k_unbiased,
        "n_contaminated": sum(1 for r in rows if r.get("contaminated")),
        "pass_at_1_pre_canary": (
            _mean([float(bool(rows[i].get("is_correct_pre_canary"))) for i in gidx if sidx[i] == 0])
            if n_graded and all(sidx[i] is not None for i in gidx) and any(sidx[i] == 0 for i in gidx)
            else None
        ),
    }

    if benchmark == "deepsearchqa":
        if len(set(counts.values())) > 1:
            raise ValueError(
                "DeepSearchQA F1 aggregation requires the same number of samples per question"
            )
        scores = {
            i: score_deepsearchqa(rows[i].get("eval_output"), rows[i].get("answer", _GOLD_NOT_GIVEN))
            for i in gidx
        }
        mean_f1 = mean_f1_std = None
        mean_f1_splits = None
        if n_graded:
            by_q: Dict[Any, List[float]] = {}
            for i in gidx:
                by_q.setdefault(qids[i], []).append(scores[i]["f1"])
            mean_f1 = _mean([_mean(v) for v in by_q.values()])
            if not n_judge_errors and all(sidx[i] is not None for i in gidx):
                splits = [
                    _mean([scores[i]["f1"] for i in gidx if sidx[i] == s])
                    for s in sorted({sidx[i] for i in gidx})
                ]
                if len(splits) > 1:
                    mean_f1_splits = splits
                    mean_f1_std = statistics.stdev(splits)
        result["mean_f1"] = mean_f1
        result["mean_f1_std"] = mean_f1_std
        result["mean_f1_splits"] = mean_f1_splits
        result["dsqa_categories"] = {
            name: (sum(1 for i in gidx if scores[i]["category"] == name) / n_graded if n_graded else None)
            for name in DSQA_CATEGORIES
        }
    return result


def headline(summary: Dict[str, Any]) -> Tuple[str, Optional[float]]:
    """The number the paper reports: Mean-F1 for DeepSearchQA, else avg@k (pass@1 when k=1)."""
    if summary.get("benchmark") == "deepsearchqa":
        return "mean_f1", summary.get("mean_f1")
    if summary.get("k", 1) >= 2:
        return f"avg@{summary['k']}", summary.get("avg_at_k")
    return "pass@1", summary.get("pass_at_1")
