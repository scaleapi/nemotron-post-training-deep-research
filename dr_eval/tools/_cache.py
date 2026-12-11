"""The process-local cache of raw provider results (Serper JSON per query, Jina page per URL).

The eval ran with it on: one byte-bounded LRU per process, shared by every rollout and both web
tools. A repeat of a query or URL (in any rollout of the process) gets the stored raw result and
no provider request. The source gate, rendering and the summarizer still run on every call, so
only the raw fetch is reused. There is no expiry: entries leave only by LRU eviction.

DR_TOOL_LOCAL_CACHE=0 turns it off (default 1, as the eval ran). The eval's shared cache layer
was off (DISABLE_TOOL_CACHE=1) and is not ported.
"""

import hashlib
import inspect
import json
import os
import threading
from collections import OrderedDict
from functools import wraps
from typing import Any, Callable, List, Optional

from dr_eval.tools._common import _looks_like_challenge_page

# Port of tongyi_tools.py:_LOCAL_LRU_MAX_BYTES (TOOL_LOCAL_LRU_MAX_BYTES unset).
LOCAL_CACHE_MAX_BYTES = 128 * 1024 * 1024


def _cache_enabled() -> bool:
    return os.environ.get("DR_TOOL_LOCAL_CACHE", "1").strip().lower() not in ("0", "false", "no", "off")


# Port of tongyi_tools.py:_is_cacheable_result.
def _is_cacheable_result(result: Any) -> bool:
    """Only real answers are stored. Not stored: None, "", the visit failure sentinel, the
    "No results found" sentinel and bot-check pages (a retry may do better on each)."""
    if not isinstance(result, str):
        return result is not None
    if not result:
        return False
    if result.startswith("[visit] Failed"):
        return False
    if result.startswith("No results found"):
        return False
    if _looks_like_challenge_page(result):
        return False
    return True


# Port of tongyi_tools.py:_LocalLRU.
class _LocalLRU:
    """Threadsafe, byte-size-bounded LRU. Stores raw Python values by reference."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max(0, max_bytes)
        self._items: "OrderedDict[str, tuple[Any, int]]" = OrderedDict()
        self._total_bytes = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> Any:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            self._items.move_to_end(key)
            return entry[0]

    def put(self, key: str, value: Any, size_bytes: int) -> None:
        if self._max_bytes == 0 or size_bytes > self._max_bytes:
            return
        with self._lock:
            existing = self._items.pop(key, None)
            if existing is not None:
                self._total_bytes -= existing[1]
            self._items[key] = (value, size_bytes)
            self._total_bytes += size_bytes
            while self._total_bytes > self._max_bytes and self._items:
                _, (_, evicted_size) = self._items.popitem(last=False)
                self._total_bytes -= evicted_size

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._total_bytes = 0


# The one cache of this process, read at import as the internal module did. None when off.
_local_cache: Optional[_LocalLRU] = _LocalLRU(LOCAL_CACHE_MAX_BYTES) if _cache_enabled() else None


# Port of the internal cache library's generate_cache_key (as pinned: the key the
# internal LRU used.
def generate_cache_key(tool_name: str, key_args: dict) -> str:
    key_json = json.dumps(key_args, sort_keys=True, default=str)
    key_string = f"{tool_name}:{key_json}"
    return hashlib.md5(key_string.encode()).hexdigest()


# Port of the internal cache library's bind_arguments and filter_args (as pinned.
def _key_args(func: Callable, args: tuple, kwargs: dict, args_to_consider: List[str]) -> dict:
    bound = inspect.signature(func).bind(*args, **kwargs)
    bound.apply_defaults()
    return {k: v for k, v in dict(bound.arguments).items() if k in args_to_consider}


# Port of tongyi_tools.py:_local_then_remote, without the shared cache layer below it and
# without the hit/miss metrics.
def local_cached(tool_name: str, args_to_consider: List[str]) -> Callable:
    """Serve ``func`` from the process-local cache, keyed on ``tool_name`` and ``args_to_consider``."""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            cache = _local_cache
            if cache is None:
                return func(*args, **kwargs)
            try:
                cache_key = generate_cache_key(
                    tool_name, _key_args(func, args, kwargs, args_to_consider)
                )
            except Exception:
                return func(*args, **kwargs)

            cached = cache.get(cache_key)
            if cached is not None:
                return cached

            result = func(*args, **kwargs)
            if _is_cacheable_result(result):
                size = len(result.encode("utf-8")) if isinstance(result, str) else 0
                cache.put(cache_key, result, size)
            return result

        return wrapper

    return decorator


def clear_local_cache() -> None:
    """Empty the process-local cache (for tests, or between independent runs in one process)."""
    if _local_cache is not None:
        _local_cache.clear()
