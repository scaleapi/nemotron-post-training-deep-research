"""Run the deep-research agent on one benchmark against a served model and write one row per sample.

    python scripts/run_eval.py --benchmark gaia --input data/gaia_text.jsonl --output runs/gaia.jsonl \
        --base-url http://localhost:8000/v1 --model ScaleAI/Nemotron-3.5-Lightning-30B-A3B-DeepResearch

Each input row is {"id", "messages", "metadata"} (scripts/prepare_data.py writes them). Each question runs k
times (ids <qid>__k0 .. __k{k-1}). The output rows are what scripts/grade.py reads. A rerun with the same
--output skips the ids already written, so an interrupted run resumes.
"""
import argparse
import asyncio
import copy
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import openai
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dr_eval import loop  # noqa: E402
from dr_eval.errors import APICredentialError  # noqa: E402
from dr_eval.messages import configure_tool_executor  # noqa: E402
from dr_eval.tools import build_tools  # noqa: E402

BENCHMARKS = ("hle", "gaia", "browsecomp", "deepsearchqa")
# The Hugging Face revision of the released checkpoint (public release, 2026-12-01).
MODEL_REVISION = "2ac392d7505ae52db385fe1f4089c451ff914401"
TIMEOUT_SECONDS = 2400  # one model request; long generations at 131k context take minutes
logger = logging.getLogger("run_eval")


def load_config(path: str, benchmark: str) -> dict:
    cfg = yaml.safe_load(open(path))
    gen = copy.deepcopy(cfg["gen_kwargs"])
    gen.update(copy.deepcopy((cfg.get("benchmarks") or {}).get(benchmark) or {}))
    return {**cfg, "gen_kwargs": gen}


def check_tokenizer(source: str, revision: str = None) -> None:
    """The context reset counts tokens with the served model's tokenizer. Fail now rather than let the
    count fall back to another tokenizer and reset at the wrong point."""
    from transformers import AutoTokenizer

    try:
        AutoTokenizer.from_pretrained(source, trust_remote_code=True, revision=revision or None)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"cannot load the tokenizer {source!r} ({type(e).__name__}: {e}); pass --tokenizer <path or HF id>")


def check_python_sandbox(tools) -> None:
    """One sandboxed python call before the run: a sandbox that cannot start would turn every python call of
    every rollout into a tool error the model reads, and the run would look healthy."""
    py = next(t for t in tools if getattr(t, "name", "") == "python_interpreter")
    try:
        out = json.loads(py(code="print(1 + 1)"))
    except Exception as e:  # noqa: BLE001
        out = {"stdout": "", "stderr": f"{type(e).__name__}: {e}"}
    if (out.get("stdout") or "").strip() != "2":
        sys.exit("the python sandbox does not run: " + (out.get("stderr") or str(out))[:500] + "\n"
                 "Install bubblewrap. If bwrap cannot reach the venv's base interpreter, put the venv where "
                 "other users can traverse, or set DR_PYTHON_WIDEN_ANCESTORS=1 to let the sandbox add o+x to "
                 "its parent folders.")


def resume_output(path: str) -> set:
    """Ids already done in `path`. Rows that ended in an error (for example the server was down) are removed
    so they run again; a last line cut by a killed process is dropped."""
    if not os.path.exists(path):
        return set()
    kept, dropped, repaired = [], 0, False
    for line in open(path):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            dropped += 1
            continue
        if row.get("error") is not None or row.get("trajectory") is None:
            dropped += 1
            continue
        if not line.endswith("\n"):
            # A last row with no newline: without the rewrite below, the next appended row would
            # join it on one line.
            line += "\n"
            repaired = True
        kept.append(line)
    if dropped or repaired:
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            fh.writelines(kept)
        os.replace(tmp, path)
    if dropped:
        logger.info("resume: %d failed or cut rows removed from %s and will run again", dropped, path)
    return {json.loads(line)["id"] for line in kept}


def grading_fields(benchmark: str, row: dict) -> dict:
    """The fields scripts/grade.py reads, from a prepared dataset row."""
    meta = row.get("metadata") or {}
    question = [m for m in row["messages"] if m.get("role") == "user"][-1]["content"]
    out = {"question": question, "answer": meta.get("gt_final_answer")}
    if benchmark == "deepsearchqa":
        out["answer_type"] = meta.get("answer_type")
    if benchmark in ("hle", "browsecomp") and meta.get("canary"):
        out["canary"] = meta["canary"]
    return out


async def run_sample(sem, args, cfg, tools, client, row, k_idx, out_fh, lock):
    sample_id = f"{row['id']}__k{k_idx}"
    async with sem:
        started = datetime.now(timezone.utc)
        counters: dict = {}
        token = loop.ROW_TOOL_COUNTERS.set(counters)
        error, trajectory = None, None
        kwargs = dict(copy.deepcopy(cfg["gen_kwargs"]))
        if args.prompt_date:
            kwargs["prompt_date"] = args.prompt_date
        try:
            trajectory = await loop.agent_acompletion(
                messages=copy.deepcopy(row["messages"]),
                model=args.model,
                tools=tools,
                _acompletion=client.chat.completions.create,
                max_turns=cfg["max_turns"],
                **kwargs,
            )
            trajectory = [m.model_dump() if hasattr(m, "model_dump") else m for m in trajectory]
        except APICredentialError:
            raise
        except Exception as e:  # noqa: BLE001 - the row is written with its error and graded as a zero
            error = {"type": type(e).__name__, "message": str(e)[:2000]}
            logger.warning("%s: rollout failed: %s", sample_id, error["type"])
        finally:
            loop.ROW_TOOL_COUNTERS.reset(token)
        result = {
            "id": sample_id,
            "benchmark": args.benchmark,
            **grading_fields(args.benchmark, row),
            "trajectory": trajectory,
            "error": error,
            "tool_counters": counters,
            "started_at": started.isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "metadata": row.get("metadata"),
        }
        async with lock:
            out_fh.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
            out_fh.flush()


async def main_async(args):
    cfg = load_config(args.config, args.benchmark)
    for name, value in (cfg.get("tool_rules") or {}).items():
        os.environ[name] = str(value)
    os.environ["DR_SERVED_TOKENIZER"] = args.tokenizer or args.model
    os.environ["DR_SERVED_TOKENIZER_REVISION"] = args.revision or ""
    check_tokenizer(os.environ["DR_SERVED_TOKENIZER"], args.revision)

    rows = [json.loads(line) for line in open(args.input) if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    k = args.k or cfg["k"]
    done = resume_output(args.output)
    todo = [(r, i) for r in rows for i in range(k) if f"{r['id']}__k{i}" not in done]
    logger.info("%d questions x k=%d: %d samples to run, %d already written", len(rows), k, len(todo), len(done))

    tools = build_tools(args.benchmark)
    check_python_sandbox(tools)
    concurrency = args.concurrency or cfg["concurrency"]
    configure_tool_executor(concurrency + 8)  # sync tools run in this pool, as the original runner sized it
    client = openai.AsyncClient(
        api_key=args.api_key or os.environ.get("POLICY_API_KEY") or "EMPTY",
        base_url=args.base_url,
        timeout=TIMEOUT_SECONDS,
        http_client=httpx.AsyncClient(
            timeout=TIMEOUT_SECONDS,
            limits=httpx.Limits(max_connections=1024, max_keepalive_connections=1024),
        ),
    )
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(args.output, "a") as out_fh:
        await asyncio.gather(*(run_sample(sem, args, cfg, tools, client, r, i, out_fh, lock) for r, i in todo))
    logger.info("done in %.0f s -> %s", time.time() - t0, args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", required=True, choices=BENCHMARKS,
                   help="also the source-gate key: blocks known sites that publish this benchmark's answers")
    p.add_argument("--input", required=True, help="prepared dataset jsonl (scripts/prepare_data.py)")
    p.add_argument("--output", required=True, help="rollouts jsonl (appended; existing ids are skipped)")
    p.add_argument("--base-url", default="http://localhost:8000/v1", help="the vLLM OpenAI-compatible endpoint")
    p.add_argument("--model", default="ScaleAI/Nemotron-3.5-Lightning-30B-A3B-DeepResearch",
                   help="the served model name")
    p.add_argument("--tokenizer", default=None, help="tokenizer path or HF id (default: --model)")
    p.add_argument("--revision", default=MODEL_REVISION,
                   help="Hugging Face revision of the tokenizer (default: the released checkpoint's; a local path "
                        "ignores it; pass an empty string for the latest)")
    p.add_argument("--api-key", default=None, help="key for the policy endpoint (default EMPTY)")
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "table2_rl.yaml"))
    p.add_argument("--k", type=int, default=None, help="samples per question (default: config, 3)")
    p.add_argument("--concurrency", type=int, default=None, help="rollouts in flight (default: config, 64)")
    p.add_argument("--limit", type=int, default=None, help="first N questions only (smoke runs)")
    p.add_argument("--prompt-date", default=None,
                   help="YYYY-MM-DD for the system prompt's date (default: today). The paper's dates are in "
                        "the README")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
