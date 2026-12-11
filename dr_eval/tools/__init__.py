"""The eval's three tools: search (Serper), visit (Jina Reader + summarizer), python (bwrap sandbox).

Environment variables, read when a tool is called:

- SERPER_API_KEY: search.
- JINA_API_KEY: visit page reads.
- SUMMARY_API_BASE, SUMMARY_API_KEY, SUMMARY_MODEL_NAME: the visit summarizer, any
  OpenAI-compatible chat endpoint (the paper used Gemini 3.1 Flash Lite).

Read by ``build_tools``:

- PYTHON_TIMEOUT_SECONDS: python wall-clock limit, default 30 (the eval's value).
- DR_PYTHON_ENVIRONMENT: ``bwrap`` (default, what the eval ran) or ``local`` (no sandbox).

Read by the python sandbox: DR_PYTHON_BWRAP_SHARE_NET (default 1, the eval's value) and
DR_PYTHON_WIDEN_ANCESTORS (default 0; 1 allows a one-time o+x change to the interpreter's ancestor directories when bwrap cannot reach it).

Read at import: DR_TOOL_LOCAL_CACHE (default 1, as the eval ran; 0 turns off the process-local
cache of raw search results and raw pages, see _cache.py).

A missing key or a provider auth/billing failure raises dr_eval.errors.APICredentialError. The
tools never catch it; the runner must stop the run on it.
"""

import os
from typing import Optional

from dr_eval.tools._cache import clear_local_cache
from dr_eval.tools.python import PYTHON_TIMEOUT_SECONDS, PythonInterpreter
from dr_eval.tools.search import Search
from dr_eval.tools.source_gate import resolve_benchmark_key
from dr_eval.tools.visit import Visit

__all__ = ["PythonInterpreter", "Search", "Visit", "build_tools", "clear_local_cache"]

_GATE_OFF_VALUES = ("off", "none", "false", "0")


def _timeout_from_env() -> float:
    raw = (os.environ.get("PYTHON_TIMEOUT_SECONDS") or "").strip()
    if not raw:
        return PYTHON_TIMEOUT_SECONDS
    value = float(raw)
    # An integral value stays an int so the timeout message reads "30 seconds", as the eval's did.
    return int(value) if value.is_integer() else value


def build_tools(blocked_benchmark: Optional[str]) -> list:
    """[Search, Visit, PythonInterpreter] in the preset's order (tongyi_search, tongyi_visit,
    python_interpreter), each gated on ``blocked_benchmark``.

    ``blocked_benchmark`` is hle, gaia, browsecomp, deepsearchqa (or a variant of one, such as
    ``browsecomp_zh``), or None / "off" for no gate. Any other value raises: an unknown key would
    leave the run ungated while it reads as gated.
    """
    key: Optional[str] = None
    if blocked_benchmark is not None and blocked_benchmark.strip().lower() not in _GATE_OFF_VALUES:
        key = resolve_benchmark_key(blocked_benchmark)
        if not key:
            raise ValueError(
                f"blocked_benchmark={blocked_benchmark!r} is not a known gate key; use one of "
                "hle, gaia, browsecomp, deepsearchqa, or None for no gate."
            )
    environment = (os.environ.get("DR_PYTHON_ENVIRONMENT") or "bwrap").strip()
    return [
        Search(blocked_benchmark=key),
        Visit(blocked_benchmark=key),
        PythonInterpreter(
            environment=environment,
            timeout_seconds=_timeout_from_env(),
            blocked_benchmark=key,
        ),
    ]
