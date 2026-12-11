"""Grade rollouts with the Table 2 grader and print the benchmark metrics.

    python scripts/grade.py --benchmark gaia --input rollouts.jsonl --output graded.jsonl

Judges (the prompts and parsing of the internal `internal` grader profile, with replacement
judges; README "Judges" gives the paper's judges and the parity check):
    hle, browsecomp   openai/gpt-6.1-terra on the HLE judge template (no sampling parameters)
    gaia              openai/gpt-6-luna, MATCH/MISMATCH template (no sampling parameters)
    deepsearchqa      gemini/gemini-3.8-flash, DeepSearchQA rubric, temperature 0

Keys: OPENAI_API_KEY (hle, browsecomp, gaia) and GEMINI_API_KEY (deepsearchqa). To send every
judge request to one OpenAI-compatible endpoint instead (for example a LiteLLM proxy that serves
these model ids), pass --api-base and put that endpoint's key in JUDGE_API_KEY.

Env knobs: DR_GRADE_MAX_CONCURRENT (default 50), DR_GRADE_JUDGE_RETRIES (default 5),
DR_GRADE_JUDGE_TIMEOUT (seconds, default 300).

The input row format is in dr_eval/grading/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dr_eval.grading import BENCHMARKS, JudgeEndpoint, grade_rows, headline, is_judge_error, summarize  # noqa: E402

# Questions per full benchmark set. A file with fewer is refused unless --allow-partial (the internal grader
# skipped incomplete files rather than score them).
FULL_SET_QUESTIONS = {"hle": 2158, "gaia": 103, "browsecomp": 1266, "deepsearchqa": 900}


def _read_jsonl(path: str) -> list:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _source_sha256(row: dict) -> str:
    """sha256 of an input row. The graded row keeps it, so a resume reuses a verdict only for the
    same rollout: a sample that run_eval.py ran again has a new row and is graded again."""
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=sorted(BENCHMARKS))
    ap.add_argument("--input", required=True, help="rollouts JSONL (one row per sample)")
    ap.add_argument("--output", required=True, help="graded JSONL to write")
    ap.add_argument(
        "--api-base",
        default=os.environ.get("JUDGE_API_BASE") or None,
        help="OpenAI-compatible base URL for every judge request (key from JUDGE_API_KEY)",
    )
    ap.add_argument("--max-concurrent", type=int, default=None)
    ap.add_argument("--summary", default=None, help="also write the metrics as JSON here")
    ap.add_argument("--allow-partial", action="store_true",
                    help="grade a file that does not cover the full question set (smoke runs); not a benchmark score")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)

    endpoint = JudgeEndpoint()
    if args.api_base:
        key = os.environ.get("JUDGE_API_KEY")
        if not key:
            ap.error("--api-base needs the endpoint key in JUDGE_API_KEY")
        endpoint = JudgeEndpoint(api_base=args.api_base, api_key=key)

    rows = _read_jsonl(args.input)
    questions = {str(r["id"]).rsplit("__k", 1)[0] for r in rows}
    full = FULL_SET_QUESTIONS[args.benchmark]
    if len(questions) != full and not args.allow_partial:
        ap.error(f"{args.input} has {len(questions)} questions; the full {args.benchmark} set has {full}. "
                 "Finish the run, or pass --allow-partial for a smoke check (not a benchmark score).")

    # Resume: keep earlier verdicts for the same rows (the judges are not deterministic, so a
    # regrade would change them); grade only the rows with no verdict, a judge error, or a rollout
    # that changed since it was graded (source_sha256).
    sources = {r["id"]: _source_sha256(r) for r in rows}
    previous = {}
    if os.path.exists(args.output):
        for r in _read_jsonl(args.output):
            if ("is_correct" in r and not is_judge_error(r.get("eval_output"))
                    and r.get("source_sha256") == sources.get(r["id"])):
                previous[r["id"]] = r
    todo = [r for r in rows if r["id"] not in previous]
    if previous:
        logging.info("reusing %d graded rows from %s; grading %d", len(rows) - len(todo), args.output, len(todo))
    fresh = {r["id"]: r for r in grade_rows(todo, args.benchmark, endpoint=endpoint,
                                            max_concurrent=args.max_concurrent)} if todo else {}
    for rid, g in fresh.items():
        g["source_sha256"] = sources[rid]
    graded = [previous.get(r["id"]) or fresh[r["id"]] for r in rows]
    tmp = args.output + ".tmp"
    with open(tmp, "w") as fh:
        for row in graded:
            fh.write(json.dumps(row) + "\n")
    os.replace(tmp, args.output)

    summary = summarize(graded, args.benchmark)
    name, value = headline(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "split_accs"}, indent=1))
    print(f"{args.benchmark}: {name} = {value if value is None else round(100 * value, 2)}")
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
