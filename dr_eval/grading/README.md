# dr_eval.grading

Grades rollouts the way the Table 2 RL row was graded (the internal grader's `internal` profile), with
replacement judges: the paper's judges are shut down or will be (the repository README, "Judges").

```
python scripts/grade.py --benchmark <hle|gaia|browsecomp|deepsearchqa> \
    --input rollouts.jsonl --output graded.jsonl [--summary metrics.json] [--api-base URL]
```

## Judges

| benchmark | judge (litellm model id) | prompt | sampling | metric |
|---|---|---|---|---|
| hle | `openai/gpt-6.1-terra` | HLE judge template, JSON schema reply | none | avg@3 |
| browsecomp | `openai/gpt-6.1-terra` | HLE judge template, JSON schema reply | none | avg@3 |
| gaia | `openai/gpt-6-luna` | MATCH / MISMATCH template | none | avg@3 |
| deepsearchqa | `gemini/gemini-3.8-flash` | DeepSearchQA rubric (excessive-answer bullet clarified) | temperature 0 | Mean-F1 |

Keys: `OPENAI_API_KEY` for the OpenAI judges, `GEMINI_API_KEY` for Gemini. With `--api-base`
(or `JUDGE_API_BASE`), every request goes to that OpenAI-compatible endpoint with the key in
`JUDGE_API_KEY`, and the `model` field is the judge id above, unchanged.

Env: `DR_GRADE_MAX_CONCURRENT` (50), `DR_GRADE_JUDGE_RETRIES` (5), `DR_GRADE_JUDGE_TIMEOUT` (300 s).

## Input row (one JSON object per line, one line per sample)

| field | type | content |
|---|---|---|
| `id` | str | `<qid>__k<n>`: question id and sample index (0, 1, 2 for k = 3) |
| `question` | str | the question text as the dataset states it (the last message of the dataset prompt), without the answer-format suffix the loop adds |
| `answer` | any | the reference answer as the dataset stores it. It is put into the judge prompt with `str.format`, so keep its JSON type (a string for all four benchmarks) |
| `answer_type` | str | DeepSearchQA only: `Single Answer` or `Set Answer` |
| `canary` | str | HLE and BrowseComp: the dataset's canary string. Omit it for GAIA and DeepSearchQA |
| `trajectory` | list | the loop's full message list for this sample (`response_messages`), including the out-of-band `system` markers such as `<protocol>nemo_gym_ourtools</protocol>`. `null` or `[]` for a rollout that failed |

## What the grader does per row

1. Answer: the last assistant message with text after its last `</think>` (tool-call markup
   removed), then the last `Exact Answer:` block up to `Confidence:`. With no such block, the
   whole message is the answer.
2. No trajectory, or an empty answer: a placeholder verdict, `is_correct = false`, no judge call.
3. One judge request (`model`, `messages`, `response_format` for HLE and BrowseComp, sampling).
4. The reply is parsed into `is_correct`. A DeepSearchQA reply that lists no gold item is asked
   again. A request that still fails after 3 passes (15 s, then 30 s apart) keeps the
   judge-error placeholder: the row is UNGRADED and left out of every metric.
5. Canary: when `canary` occurs in `json.dumps(trajectory)`, `is_correct` becomes false
   (`is_correct_pre_canary` keeps the judge verdict, `contaminated` is true).

## Output row

The input fields plus `pred_answer`, `eval_output` (the judge reply text, or a placeholder dict),
`is_correct`, `is_correct_pre_canary`, `judge_failed`, `contaminated`, `contamination_checked`,
and the grader stamp (`grader_profile`, `grader_judge`, `grader_sampling`, `grader_mode`,
`deviates_from_official`).

## Metrics (`metrics.summarize`)

* pass@1: accuracy of the `__k0` samples (graded rows only).
* avg@k: mean of the k per-sample accuracies. Not reported while any row is ungraded.
* pass@k: any of the first k samples is correct; also the unbiased estimator.
* DeepSearchQA Mean-F1: set F1 per graded row (precision = found / (found + excessive),
  recall = found / gold items), averaged per question, then over questions.
