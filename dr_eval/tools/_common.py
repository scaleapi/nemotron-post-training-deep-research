"""Helpers shared by the search and visit tools."""

import ast
import json
import logging
import os
from typing import Optional

from dr_eval.errors import APICredentialError

logger = logging.getLogger(__name__)


# Port of the original harness's _fatal_credential_error.
# The internal tool hard-exited the worker with os._exit(1). Here it raises APICredentialError,
# which the tools never catch, so the runner stops the run on it.
def _fatal_credential_error(reason: str):
    """Log and raise a credential error: a missing key or an auth/billing failure (HTTP 401/402
    from Jina, 401/402/403 from Serper) fails every later call the same way."""
    logger.error("FATAL CREDENTIAL ERROR: %s", reason)
    raise APICredentialError(reason)


# Port of the original harness's _coerce_json_list_arg.
def _coerce_json_list_arg(value):
    """Coerce a stringified list argument (e.g. '["a","b"]') back into a real list.

    The qwen3_coder tool parser can pass a list argument through as its raw string form. Without
    this, search would send the whole string as one exact-phrase query. json.loads handles double
    quotes and ast.literal_eval single quotes. Plain strings and real lists pass through unchanged.
    """
    if isinstance(value, str):
        s = value.strip()
        if len(s) >= 2 and s[0] == "[" and s[-1] == "]":
            for _parse in (json.loads, ast.literal_eval):
                try:
                    parsed = _parse(s)
                except Exception:
                    continue
                if isinstance(parsed, list):
                    return [str(v) for v in parsed]
    return value


def _env(name: str):
    """``os.environ`` value, with an empty string read as unset (the original tool library get_from_env_or_secret)."""
    return os.environ.get(name) or None


# Port of tongyi_tools.py:_CHALLENGE_SIGNATURES. Bot-wall signature -> corroborators.
# A signature matches when it is present AND (it has no corroborators, or one corroborator is too).
_CHALLENGE_SIGNATURES: dict = {
    "enable javascript and cookies to continue": (),
    "checking your browser before accessing": (),
    "verifying you are human": (),
    "attention required! | cloudflare": (),
    "cf-browser-verification": (),
    "ddos protection by": (),
    "please complete the security check": (),
    "just a moment": ("javascript", "cloudflare", "cf-", "captcha"),
}


# Port of tongyi_tools.py:_match_signature.
def _match_signature(text: str, signatures: dict, head: int = 0) -> Optional[str]:
    """Return the first matching signature key, else None. ``head`` limits the scan to N chars."""
    scan = text.lower() if head <= 0 else text[:head].lower()
    for sig, corroborators in signatures.items():
        if sig in scan and (not corroborators or any(c in scan for c in corroborators)):
            return sig
    return None


# Port of tongyi_tools.py:_challenge_signature.
def _challenge_signature(text: str) -> Optional[str]:
    """The matched bot-wall signature in the first 2000 characters, or None."""
    return _match_signature(text, _CHALLENGE_SIGNATURES, head=2000)


# Port of tongyi_tools.py:_looks_like_challenge_page.
def _looks_like_challenge_page(text: str) -> bool:
    return _challenge_signature(text) is not None
