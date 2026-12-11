# Nemotron post-training for deep research: evaluation code

This repository runs the deep-research evaluation of
[ScaleAI/Nemotron-3.5-Lightning-30B-A3B-DeepResearch](https://huggingface.co/ScaleAI/Nemotron-3.5-Lightning-30B-A3B-DeepResearch)
with the setting of the paper's Table 2 row for this model:

| Benchmark | Questions | Metric | Paper |
|---|---|---|---|
| HLE (text-only) | 2,158 | accuracy, avg@3 | 37.2 |
| GAIA (text-only validation) | 103 | accuracy, avg@3 | 80.6 |
| BrowseComp | 1,266 | accuracy, avg@3 | 46.4 |
| DeepSearchQA | 900 | Mean-F1, avg@3 | 76.0 |

The code is the harness that produced these numbers, with internal infrastructure removed. Every string the
model or a judge reads is the same, except that the python truncation note uses a renamed variable. The python
sandbox differs in three ways: it binds less of the host, it caps the size of each file it writes, and four of
its packages are newer, for security fixes (see [The python sandbox](#the-python-sandbox)).

The paper's judges are shut down or will be, so the grader uses replacement judges. On the paper's own rollouts,
the replacements give HLE, GAIA and DeepSearchQA scores within 1 point of the paper's, and a BrowseComp score
1.7 points higher (see [Judges](#judges)).

## The setting

- **Agent loop:** NVIDIA NeMo Gym's BrowseComp agent rules.
  - A turn with no tool call is the final answer.
  - Every tool call of a turn runs.
  - Each tool result carries `[N turns remaining out of 400]`.
  - A system note appears at steps 100, 200 and 350.
  - A rollout that ends with no answer runs again, up to 3 attempts.
- **Budget:** 400 turns, 32,768 output tokens per turn, 131,072-token context.
- **Sampling:** temperature 1.0, top_p 0.95.
- **Context:**
  - Past reasoning stays in the prompt.
  - When the prompt passes 97,280 tokens (BrowseComp: 50,000), the history is cut to the system prompt, the
    question and the last 3 tool rounds (fewer if 3 do not fit). Each kept assistant turn keeps only its tool
    call, and the reset uses one of the 400 steps.
- **Tools:**
  - `search`: Serper (Google).
  - `visit`: Jina Reader, then a summarizer model. The paper used Gemini 3.1 Flash-Lite
    (`gemini-3.1-flash-lite`). The code samples it at temperature 0.7.
  - `python_interpreter`: a bubblewrap sandbox, 30 s limit.
- **Tool rules of the RL training loop, on for this row:**
  - A quoted search with no results runs again without quotes.
  - Common imports are added to python code.
  - An empty python output gets a hint.
  - An exact repeat call is answered from memory.
  - Visits to search-result pages are refused.
  - Bot-check pages are reported as errors.
- **Source gate:** search results and page visits from known sites that publish the benchmark's questions or
  answers are blocked (the name-based gate, snapshot 2026-07-15).
- **Judges:** the paper used these:
  - o3-mini for HLE and BrowseComp (HLE judge template).
  - gpt-4.1-2025-04-14 for GAIA.
  - gemini-2.5-flash for DeepSearchQA (the official Mean-F1 rubric, with its excessive-answer instruction clarified).

  They are shut down or will be, so the grader uses replacement judges with the same prompts (see [Judges](#judges)).

All values are in `configs/table2_rl.yaml`.

## Requirements

- Linux x86_64 with 2 x H100 80GB (or equivalent), and an NVIDIA driver for CUDA 13.0 or later (tested: 580).
- Python 3.12. The eval ran CPython 3.12.13. `pip install` refuses other versions.
- `bubblewrap` for the python sandbox (`apt-get install bubblewrap`).
- About 60 GB of disk for the model weights.
- Hugging Face access to the gated datasets `cais/hle` and `gaia-benchmark/GAIA`: request access on each dataset
  page, then run `hf auth login`.
- API keys for search, page reads, the summarizer and the judges (see [Environment variables](#environment-variables)).

## Run

1. Install into a new Python 3.12 virtual environment:

   ```bash
   python3.12 -m venv .venv && . .venv/bin/activate
   pip install -e .
   pip install -r dr_eval/tools/sandbox_requirements.txt
   ```

   The second line installs the packages that model code can import in the python sandbox, at the versions of
   the eval image except four (see [The python sandbox](#the-python-sandbox)). Install them into
   the same environment.

2. Install the vLLM build the paper used, pin the CUDA build tools to 13.0, and install FlashInfer's prebuilt
   kernels:

   ```bash
   pip install "vllm @ https://wheels.vllm.ai/6adad08767583f52eb4d2122111af0bf638ed5e6/vllm-0.27.2rc1.dev76%2Bg6adad0876-cp38-abi3-manylinux_2_28_x86_64.whl"
   pip install -r requirements/cuda-13.0-build-tools.txt
   pip install "flashinfer-jit-cache==0.6.16.post3+cu130" --index-url https://flashinfer.ai/whl/cu130
   ```

   Do not skip the second line. Without it, pip installs CUDA 13.5 build tools next to torch's CUDA 13.0 runtime,
   and vLLM fails at startup with "CUDA compiler and CUDA toolkit headers are incompatible".

   The third line is necessary on a machine with no CUDA toolkit (no `nvcc`). vLLM samples with a FlashInfer
   kernel. Without the prebuilt kernels it compiles that kernel at the first start, and with no `nvcc` the start
   fails with "Could not find nvcc". The package holds the kernels of FlashInfer 0.6.16.post3, the version this
   vLLM installs, built for CUDA 13.0.

3. Serve the model (it downloads the weights at the released revision on the first start):

   ```bash
   bash scripts/serve_vllm.sh
   ```

   The arguments are `[MODEL] [PORT]`: by default the Hugging Face id at the released revision and port 8000.
   `MODEL` can be a local folder. The `REVISION` variable sets the Hub revision (default
   `2ac392d7505ae52db385fe1f4089c451ff914401`); a local folder ignores it.

   Do not add a tool parser or a reasoning parser: the loop reads the calls and the reasoning from the message
   content. The server is ready when `curl localhost:8000/v1/models` lists the model.

4. Build the benchmark files from their official sources, each pinned to a fixed version:

   ```bash
   python scripts/prepare_data.py --out data/
   ```

   In a check on 2026-12-08, the four files that this command built were equal, row for row, to the input files of
   the paper's runs. If one source fails (for example, no access to a gated set), the script
   builds the others and tells you how to build the missing one with `--only`.

5. Set the keys (see [Environment variables](#environment-variables)), then run each benchmark (k = 3 samples per
   question). `--prompt-date` sets the date in the system prompt to the paper's date for that benchmark (see
   [The paper's prompt dates](#the-papers-prompt-dates)):

   ```bash
   python scripts/run_eval.py --benchmark hle          --input data/hle_text.jsonl       --output runs/hle.jsonl          --prompt-date 2026-11-15
   python scripts/run_eval.py --benchmark gaia         --input data/gaia_text.jsonl      --output runs/gaia.jsonl         --prompt-date 2026-11-15
   python scripts/run_eval.py --benchmark browsecomp   --input data/browsecomp.jsonl     --output runs/browsecomp.jsonl   --prompt-date 2026-11-14
   python scripts/run_eval.py --benchmark deepsearchqa --input data/deepsearchqa_v2.jsonl --output runs/deepsearchqa.jsonl --prompt-date 2026-11-15
   ```

   The benchmark name also selects the source gate and, for BrowseComp, the earlier context reset. A rerun with
   the same `--output` resumes: it keeps the finished samples and runs the failed ones again. For a quick check,
   add `--limit 5 --k 1` (grade it with `--allow-partial`).

6. Grade each benchmark:

   ```bash
   python scripts/grade.py --benchmark hle          --input runs/hle.jsonl          --output runs/hle_graded.jsonl          --summary runs/hle_summary.json
   python scripts/grade.py --benchmark gaia         --input runs/gaia.jsonl         --output runs/gaia_graded.jsonl         --summary runs/gaia_summary.json
   python scripts/grade.py --benchmark browsecomp   --input runs/browsecomp.jsonl   --output runs/browsecomp_graded.jsonl   --summary runs/browsecomp_summary.json
   python scripts/grade.py --benchmark deepsearchqa --input runs/deepsearchqa.jsonl --output runs/deepsearchqa_graded.jsonl --summary runs/deepsearchqa_summary.json
   ```

   A rerun with the same `--output` keeps the earlier verdicts and grades only the rows without one.

## Time and cost

The paper's runs used 2 x H100 per process. The machine time they used, from the run records (measured):

| Benchmark | Rollouts (k = 3) | 2 x H100 hours |
|---|---|---|
| HLE | 6,474 | 111 |
| GAIA | 309 | 3 |
| BrowseComp | 3,798 | 178 |
| DeepSearchQA | 2,700 | 47 |

On one 2 x H100 machine, plan for about two weeks for all four benchmarks. The search, page-read, summarizer
and judge APIs cost about $350 to $400 for all four at our prices (an estimate from our runs; your prices can
be different). A smoke run (`--limit 5 --k 1`) of HLE took 12.5 minutes on one machine on 2026-12-07.

## Environment variables

| Variable | Used for |
|---|---|
| `SERPER_API_KEY` | search |
| `JINA_API_KEY` | page reads |
| `SUMMARY_API_BASE`, `SUMMARY_API_KEY`, `SUMMARY_MODEL_NAME` | the page summarizer: any OpenAI-compatible endpoint. For the paper's model on Google's endpoint: `SUMMARY_API_BASE=https://generativelanguage.googleapis.com/v1beta/openai/`, `SUMMARY_MODEL_NAME=gemini-3.1-flash-lite` (check the model id with your provider). A rejected key or no credit (HTTP 401, 402, 403, or 429 `insufficient_quota`) stops the run, as it does for Serper and Jina; the eval retried and went on with empty summaries |
| `OPENAI_API_KEY` | judges for HLE, BrowseComp and GAIA, when you call the providers directly |
| `GEMINI_API_KEY` | judge for DeepSearchQA, when you call the provider directly |
| `JUDGE_API_BASE`, `JUDGE_API_KEY` | send all judge requests to one OpenAI-compatible endpoint (for example a LiteLLM proxy) instead; the judge id goes unchanged as the request's `model` |
| `POLICY_API_KEY` | key for the served model, if your vLLM server needs one (or pass `--api-key`) |
| `DR_PYTHON_BWRAP_SHARE_NET` | `1` (default, the eval's value): the python sandbox shares the host network. `0`: the sandbox gets its own network with no outside access. See [The python sandbox](#the-python-sandbox) |
| `DR_PYTHON_WIDEN_ANCESTORS` | `0` (default). `1` lets the sandbox add `o+x` once to the parent folders of the base interpreter when bubblewrap cannot reach it. This is a persistent change to the host |
| `DR_PYTHON_ENVIRONMENT` | `bwrap` (default, what the eval ran) or `local` (no sandbox; for tests only) |
| `DR_PYTHON_WORKDIR` | unset in the eval: model code runs in the sandbox's own `/tmp` |
| `PYTHON_TIMEOUT_SECONDS` | python time limit, default 30 (the eval's value) |
| `DR_PYTHON_MAX_RESULT_CHARS` | characters of python output kept per call, default 1,048,576 |
| `DR_TOOL_LOCAL_CACHE` | `1` (default, as the eval ran): a repeated search query or page URL in one process reuses the stored raw provider result; the source gate and the summarizer still run |
| `DR_GRADE_JUDGE_TIMEOUT`, `DR_GRADE_JUDGE_RETRIES` | per-request judge timeout (default 300 s) and client retries (default 5) |
| `DR_GRADE_MAX_CONCURRENT` | judge requests in flight, default 50 (or pass `--max-concurrent` to `grade.py`) |
| `DR_SERVED_TOKENIZER`, `DR_SERVED_TOKENIZER_REVISION` | set by `run_eval.py` from `--tokenizer` and `--revision`; the context reset counts tokens with this tokenizer |

`configs/table2_rl.yaml` sets the tool-rule variables (`DR_SEARCH_*`, `DR_PYTHON_PREIMPORTS`,
`DR_PYTHON_EMPTY_OUTPUT_HINT`, `DR_TOOL_DEDUP`, `DR_VISIT_*`, `DR_REFUSAL_LIVELOCK_EXIT`) for each run. Do not
set them yourself.

## Judges

The paper's judges are shut down or have a shutdown date, so the grader uses a replacement judge for each
benchmark. The prompts, the reply parsing and the metrics are the paper's. To check each replacement, on
2026-12-08 we regraded the paper's own Table 2 rollouts (every row) with it and compared each verdict with the
paper's verdict:

| Benchmark | Paper's judge | Status of the paper's judge | Replacement (default) | Paper | Same rollouts, replacement judge | 95% CI of the difference | Rows with the paper's verdict |
|---|---|---|---|---|---|---|---|
| HLE | o3-mini | OpenAI shut it down on 2026-10-23 | gpt-6.1-terra | 37.18 | 36.55 (-0.63) | -1.07 to -0.22 | 6,353 of 6,474 (98.1%) |
| BrowseComp | o3-mini | OpenAI shut it down on 2026-10-23 | gpt-6.1-terra | 46.37 | 48.08 (+1.71) | +1.13 to +2.32 | 3,719 of 3,798 (97.9%) |
| GAIA | gpt-4.1-2025-04-14 | OpenAI shuts it down on 2027-01-14 | gpt-6-luna | 80.58 | 79.61 (-0.97) | -2.91 to 0.00 | 306 of 309 (99.0%) |
| DeepSearchQA | gemini-2.5-flash | From 2026-12-01 the Gemini API sends requests for it to a newer model | gemini-3.8-flash | 75.96 | 76.16 (+0.20) | -0.10 to +0.51 | 2,666 of 2,700 (98.7%) |

The scores are avg@3 accuracy (DeepSearchQA: Mean-F1, and a row counts as the same verdict when its fully
correct flag is the same). The CI is a bootstrap over questions (10,000 resamples), with the 3 samples of a
question kept together. The dates of the paper's judges are from the providers' deprecation pages, read on
2026-12-08.

Thus the HLE, GAIA and DeepSearchQA scores from the default judges are within 1 point of the paper's scores for
the same rollouts. The BrowseComp score is 1.71 points higher: compare a BrowseComp score from this grader with
48.08 (the paper's rollouts, graded here), not with the paper's 46.37 alone. The differences:
- **HLE:** gpt-6.1-terra is stricter (81 rows down, 40 up). Examples of rows it rejects and the paper's judge
  accepted: an approximate number (`2.94 seconds` for `2.98 s`) and long derivations.
- **BrowseComp:** gpt-6.1-terra is more lenient (72 rows up, 7 down). Examples of rows it accepts and the
  paper's judge rejected: a name with an added middle initial (`Manly P. Hall` for `Manly Hall`), a name
  without its title (`Mahama Duwiejua` for `Professor Mahama Duwiejua`), and a near name
  (`Union Carbide Corporation` for `Union Carbide and Carbon Corporation`).
- **GAIA:** the 3 changed rows are one question. Its reference answer has a typo ("Ploybius Plaza"), and the
  model answered "Polybius Plaza". The paper's judge accepted it. gpt-6-luna rejected it in this regrade, and
  accepted it in an earlier regrade of the same rows.
- **DeepSearchQA:** gemini-3.8-flash marks a few more answers fully correct (33 rows up, 1 down).

For scale, the paper's own judges, run again on the same rows: gemini-2.5-flash (through our proxy) gave 75.92
for DeepSearchQA (-0.04, 2,678 of 2,700 rows the same), and gpt-4.1-2025-04-14 at temperature 0 kept 307 of 309
GAIA verdicts (one changed each way). The OpenAI replacement judges take no temperature, so a regrade of the
same rows can change a few verdicts.

The judge cost of grading all the rows of the Table 2 runs, at our proxy's prices on 2026-12-08: HLE $24,
BrowseComp $12, GAIA $0.02. DeepSearchQA used 3.5 M prompt and 1.1 M completion tokens; our proxy reports no
Gemini cost.

## The paper's prompt dates

The system prompt carries a date ("Today's date: YYYY-MM-DD"). The harness sets it from the machine's clock when
each rollout starts, and the paper's runs ran on machines set to UTC. The run windows below are from the run
records. The dates follow from the windows and the UTC clock. A few rows also record the date, and all of them
agree: HLE 5 rows, GAIA 4, BrowseComp 50, DeepSearchQA 7.

| Benchmark | Run window (Pacific time) | Date in the system prompt |
|---|---|---|
| BrowseComp | 2026-11-13 5:20 PM to 2026-11-14 12:55 AM | 2026-11-14 |
| GAIA | 2026-11-15 11:09 AM to 1:46 PM | 2026-11-15 |
| DeepSearchQA | 2026-11-15 11:07 AM to 3:36 PM | 2026-11-15 |
| HLE | 2026-11-15 11:05 AM to 9:22 PM | 2026-11-15; rollouts that started after 4:00 PM (midnight UTC) had 2026-11-16 (no row records it) |

Without `--prompt-date`, a run uses today's date.

## The python sandbox

Model code runs in a bubblewrap sandbox with private mount, process, IPC and user namespaces, a read-only view of
`/usr`, `/lib`, `/lib64` and the Python environment, an empty `/tmp`, a 10 GB memory cap, a 256 MiB cap on each
file it writes and a 30 s limit.
Environment variables that look like credentials are removed before the code runs.

Two differences from the eval's sandbox, so that model code cannot read your files or reach your devices:
- The eval bound the user's home folder read-only. This sandbox does not bind it. (If your Python is installed
  inside your home folder, only that Python folder is visible.)
- The eval bound the host `/dev`. This sandbox gets bubblewrap's minimal `/dev` (no GPU devices).

Model code that does not read the home folder or a device gets the same results.

**File size.** Each file the code writes, its stdout and stderr included, stops at 256 MiB
(`SANDBOX_MAX_FILE_BYTES` in `dr_eval/tools/python.py`), so model code cannot fill your disk. The eval had no such
cap. The largest python output in the paper's 13,281 rows was 14,258,207 bytes, so no paper row reaches it.

**Truncation note.** Python stdout or stderr longer than `DR_PYTHON_MAX_RESULT_CHARS` (default 1,048,576
characters) is cut, and the model reads a note that names this variable. In the eval, the note named the
internal harness's variable instead. 11 python results in the paper's 13,281 rows got this note, all in HLE.

**Packages.** `dr_eval/tools/sandbox_requirements.txt` pins the eval image's package versions, except four that
are newer to fix CVEs:

| Package | Eval | Here | In the paper's 13,281 rows |
|---|---|---|---|
| certifi | 2026.7.22 | 2026.10.18 | only supplies CA certificates; the sandbox cannot resolve host names |
| Pillow | 12.3.0 | 13.0.0 | 9 rows imported PIL (8 HLE, 1 DeepSearchQA) |
| pypdf | 6.19.0 | 6.21.4 | 0 rows imported pypdf |
| soupsieve | 2.9.2 | 4.0.0 | 0 rows used a CSS select, the bs4 feature that runs on soupsieve |

**Network.** The eval shared the host network (`DR_PYTHON_BWRAP_SHARE_NET=1`, the default here). Of `/etc` the
sandbox sees only the loader cache (`ld.so.cache`), so it cannot resolve host names, but it can connect to an IP
address: a service on your machine, a
host on your network, or a cloud metadata endpoint (for example 169.254.169.254, which can give out cloud
credentials). Run the eval on a machine with no credentials or private services that model code could reach,
or set `DR_PYTHON_BWRAP_SHARE_NET=0`. With `0`, a connection to an IP address fails with "Network is
unreachable", which the eval's model never saw. A call by host name fails the same way with `0` and `1`
("Temporary failure in name resolution").

## Expect some variance

A rerun will not give the same numbers to the decimal, for these reasons:
- The web changes.
- The page summarizer samples at temperature 0.7.
- vLLM batching is not bit-reproducible for this model's hybrid layers.
- The system prompt carries the run date (`--prompt-date` pins it).

On GAIA, one run of 103 questions moves several points by chance. Compare avg@3 over the full sets.

## How these scores differ from the official scorers

- **GAIA:** graded by an LLM judge (gpt-6-luna; the paper used gpt-4.1), not GAIA's exact-match scorer.
- **BrowseComp:** graded by gpt-6.1-terra (the paper used o3-mini) with the HLE judge template, not simple-evals'
  gpt-4.1 grader.
- **DeepSearchQA:** the headline number is Mean-F1 at judge temperature 0. The rubric's excessive-answer
  instruction is clarified so a judge does not count an answer's own supporting text as an extra answer
  (4 of 2,730 graded rows changed). The fraction of fully correct answers is also reported. Its per-row verdict
  (`is_correct`) gives the scorer the gold answer, as Mean-F1 does, so a question whose gold is the empty set
  ("None") gets the same verdict in both. The eval's grader left the gold out there; in the paper's 2,700 rows
  this changes no verdict.

## Attribution

- The system prompt, the answer format and the loop rules are NVIDIA NeMo Gym's (Apache-2.0).
- The tool-call parser follows SkyRL's (Apache-2.0).
- The page-extractor prompt and the search and visit result formats are Tongyi DeepResearch's (Apache-2.0).
- The HLE judge prompt is from Humanity's Last Exam and OpenAI simple-evals (MIT).
- The DeepSearchQA autorater prompt is from the DeepSearchQA benchmark paper (Google DeepMind).

`NOTICE` lists the files and the license texts.

## License

Apache-2.0 (see `LICENSE` and `NOTICE`).
