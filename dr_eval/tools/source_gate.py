"""Benchmark-source gate: refuse known mirrors of a benchmark's answer key.

When a benchmark is gated, search drops results whose URL is a known mirror, visit refuses such a
URL, and the python tool refuses code that names one. The model gets a short notice instead.

The gate key is explicit (``hle``, ``gaia``, ``browsecomp``, ``deepsearchqa`` or None). The
internal harness read it from an environment variable that it derived from the input filename.
Only the URL blocklist half of the internal gate is here: the item guard was off for the eval.
"""

from typing import Optional

from dr_eval.tools.gate_lists import EFFECTIVE

_WITHHELD_PREFIX = "[source withheld for eval integrity] "
_WITHHELD_SUFFIX = (
    " Do not rely on it; find the answer through independent web search and reasoning."
)

# Port of the original harness's BLOCKED_NOTICE.
BLOCKED_NOTICE = (
    _WITHHELD_PREFIX
    + "This page is a known mirror or source of the benchmark dataset and is blocked "
    + "during evaluation."
    + _WITHHELD_SUFFIX
)

_VARIANT_SEPARATORS = ("_", "-", ".", ":", "/")


# Port of the original harness's resolve_benchmark_key.
def resolve_benchmark_key(name: Optional[str]) -> str:
    """The blocklist key for ``name``, or '' when there is no list for it.

    A variant name ("deepsearchqa_225", "browsecomp_zh") resolves to the longest key it extends
    on a separator boundary, so "gaiax" does not resolve to "gaia".
    """
    candidate = (name or "").strip().lower()
    if not candidate:
        return ""
    if candidate in EFFECTIVE:
        return candidate
    best = ""
    for key in EFFECTIVE:
        if not candidate.startswith(key) or len(key) <= len(best):
            continue
        if candidate[len(key) :].startswith(_VARIANT_SEPARATORS):
            best = key
    return best


# Port of the original harness's markers_for.
def markers_for(name: Optional[str]) -> tuple[str, ...]:
    """Blocklist markers for ``name`` (variant-aware), or () when there is no list."""
    return EFFECTIVE.get(resolve_benchmark_key(name), ())


# Port of the original harness's blocked_markers_in_text,
# with the benchmark passed in instead of read from an environment variable.
def blocked_markers_in_text(text: str, benchmark: Optional[str]) -> list[str]:
    """Which markers appear anywhere in ``text``. Empty when the gate is off."""
    substrings = markers_for(benchmark)
    if not substrings or not text or not isinstance(text, str):
        return []
    candidate = text.lower()
    return [sub for sub in substrings if sub in candidate]


# Port of the original harness's is_blocked_url, with the
# benchmark passed in instead of read from an environment variable. The extra-host list was
# unset in the eval, so it is not ported.
def is_blocked_url(url: str, benchmark: Optional[str]) -> bool:
    """True if ``url`` is a withheld source for ``benchmark``. False when the gate is off."""
    substrings = markers_for(benchmark)
    if not substrings or not url or not isinstance(url, str):
        return False
    candidate = url.lower()
    return any(s in candidate for s in substrings)
