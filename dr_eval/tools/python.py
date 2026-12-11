"""Python tool: run model-authored code in a fresh interpreter inside a bubblewrap sandbox.

The eval ran ``environment="bwrap"`` with ``DR_PYTHON_BWRAP_SHARE_NET=1`` (the sandbox keeps
the host network namespace; of /etc only the loader cache is bound, so there is no name resolution, but an IP address
such as a cloud metadata endpoint or a local server is reachable), a 30-second
timeout, a 10 GB address-space cap and no state carried between calls. The sandbox runs the
harness's own interpreter, so what model code can import is what the harness environment has
installed (see sandbox_requirements.txt).

``environment="local"`` runs the same program as a plain subprocess with no sandbox. It is not
what the eval ran; it exists for hosts without bubblewrap and for tests.
"""

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

from dr_eval.errors import LLMToolException
from dr_eval.tools.source_gate import BLOCKED_NOTICE, blocked_markers_in_text

logger = logging.getLogger(__name__)

# Port of the original harness's PYTHON_TIMEOUT_SECONDS.
PYTHON_TIMEOUT_SECONDS = 30

# Limits the sandbox program sets on itself before it runs the model's code. The memory limit is
# the eval's (written inline there as 10 * 1024 * 1024 * 1024).
SANDBOX_MEMORY_LIMIT_BYTES = 10 * 1024 * 1024 * 1024
# Not in the eval: the largest size of any file the program writes, its stdout and stderr spools
# included. Output is capped only when it is read back (_read_capped), so without this, code that
# calls os.write(1, ...) in a loop could fill the host disk before the timeout. The largest python
# output in the paper's Table 2 rows was 14,258,207 bytes, so this limit changes no row.
SANDBOX_MAX_FILE_BYTES = 256 * 1024 * 1024

# The request entry the eval sent for this tool (the original library's utils.get_json_schema(PythonInterpreter())
# under pydantic 2.13.5). Key order matters: json.dumps of this dict is what the server receives.
PYTHON_JSON_SCHEMA = {
    "type": "function",
    "function": {
        "name": "python_interpreter",
        "description": "Execute Python code and get the execution results. Each call runs in a fresh process, so variables and imports do NOT persist between calls.\n**Make sure to use print() for any output you want to see in the results.**",
        "parameters": {
            "properties": {
                "code": {
                    "description": "The Python code to execute. Remember to use print() statements for any output you want to see.",
                    "title": "Code",
                    "type": "string",
                }
            },
            "required": ["code"],
            "title": "PythonInterpreterModel",
            "type": "object",
        },
    },
}


# ---------------------------------------------------------------------------------------------
# Port of the original harness: retry a spawn that filelock's
# fork-safety audit hook refuses (a microseconds-long window; four tries).
# ---------------------------------------------------------------------------------------------
_FORK_AUDIT_MARKER = "unsafe while filelock"
_MAX_ATTEMPTS = 4
_BASE_DELAY_S = 0.02


def is_fork_audit_error(exc: BaseException) -> bool:
    """True only for filelock's fork-safety audit refusal."""
    return isinstance(exc, RuntimeError) and _FORK_AUDIT_MARKER in str(exc)


def call_fork_safe(
    fn: Callable[..., Any], *args: Any, _sleep: Callable[[float], None] = time.sleep, **kwargs: Any
) -> Any:
    """Call ``fn``, retrying when filelock's audit hook refuses the fork underneath it."""
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            return fn(*args, **kwargs)
        except RuntimeError as exc:
            if not is_fork_audit_error(exc) or attempt == _MAX_ATTEMPTS:
                raise
            _sleep(_BASE_DELAY_S * attempt)
    raise AssertionError("unreachable: the loop either returns or raises")


def run_fork_safe(
    *args: Any, _sleep: Callable[[float], None] = time.sleep, **kwargs: Any
) -> Any:
    """``subprocess.run``, retried when filelock's audit hook refuses the fork."""
    return call_fork_safe(subprocess.run, *args, _sleep=_sleep, **kwargs)


# ---------------------------------------------------------------------------------------------
# Sandbox construction. Port of the original harness.
# ---------------------------------------------------------------------------------------------
_ANCESTORS_WIDENED = False
_ANCESTORS_WIDENED_LOCK = threading.Lock()


# Port of the original harness's _widen_ancestors_for_traversal.
def _widen_ancestors_for_traversal(base: Path) -> None:
    """Give the base interpreter's ancestor directories world-traverse (o+x), once per process.

    bwrap's user namespace cannot traverse a restrictive ancestor of a venv's base interpreter,
    and then every sandboxed call fails with "Can't find source path". This is a PERSISTENT
    change to the host filesystem (o+x only, never o+r), so it is OFF unless the user sets
    DR_PYTHON_WIDEN_ANCESTORS=1. scripts/run_eval.py checks the sandbox before a run and says so when it fails.
    """
    global _ANCESTORS_WIDENED
    raw = os.environ.get("DR_PYTHON_WIDEN_ANCESTORS", "0").strip().lower()
    if raw in ("0", "false", "no", "off", ""):
        return
    if raw not in ("1", "true", "yes", "on"):
        logger.warning(
            "python sandbox: DR_PYTHON_WIDEN_ANCESTORS=%r is not a value this "
            "understands; widening because it is not an explicit 0. Use 0 to decline.",
            raw,
        )
    with _ANCESTORS_WIDENED_LOCK:
        if _ANCESTORS_WIDENED:
            return
        widened_cleanly = True
        for ancestor in [*base.parents, base]:
            try:
                mode = ancestor.stat().st_mode
                if mode & 0o001:
                    continue
                os.chmod(ancestor, mode | 0o001)
                logger.warning(
                    "python sandbox: widened %s from %s to %s (o+x) so bwrap can reach the "
                    "base interpreter at %s. This is a persistent change to the host filesystem and "
                    "is not undone; set DR_PYTHON_WIDEN_ANCESTORS=0 to decline it.",
                    ancestor,
                    oct(mode & 0o7777),
                    oct((mode | 0o001) & 0o7777),
                    base,
                )
            except OSError as exc:
                widened_cleanly = False
                logger.warning(
                    "python sandbox: could not widen %s (%s). If the sandbox now fails with "
                    '"Can\'t find source path", this is why. The next call will try again.',
                    ancestor,
                    exc,
                )
        _ANCESTORS_WIDENED = widened_cleanly


def _share_net() -> bool:
    """DR_PYTHON_BWRAP_SHARE_NET. The eval set it to 1, so unset reads as 1 here.

    The internal default was off. The public default is the eval's value, because the setting
    changes the error text model code gets for a network call.
    """
    return os.environ.get("DR_PYTHON_BWRAP_SHARE_NET", "1").strip().lower() in (
        "1",
        "true",
        "yes",
    )


# Port of the original harness's _build_bwrap_command, with two binds removed for public use.
def _build_bwrap_command(python_root: Path) -> List[str]:
    """A minimal bubblewrap sandbox: private mount/pid/ipc/user namespaces, read-only system and
    Python trees, a tmpfs /tmp as the working directory.

    Two differences from the eval's sandbox, so that model code cannot read the host user's files
    or reach host devices:
    - The eval bound the user's home folder read-only. This sandbox does not bind it.
    - The eval bound the host /dev (``--dev-bind /dev /dev``). This sandbox gets bubblewrap's
      minimal /dev (``--dev /dev``: null, zero, full, random, urandom, tty, shm, pts).
    Model code that does not read the home folder or a device sees the same results."""
    # fmt: off
    cmd = [
        "bwrap",
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
    ]
    # --share-net keeps the parent's network namespace (needed where bwrap cannot create one,
    # e.g. gVisor). Of /etc only ld.so.cache is bound, so sandboxed code still has no name resolution.
    if _share_net():
        cmd.insert(cmd.index("--unshare-all") + 1, "--share-net")
    cmd += [
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/lib", "/lib",
        "--ro-bind", "/lib64", "/lib64",
        # The loader cache only (no resolv.conf, hosts or nsswitch.conf). Without it the loader
        # searches only /lib and /usr/lib, and an interpreter whose libpython is elsewhere fails to
        # start: the official python Docker images keep libpython3.12.so.1.0 in /usr/local/lib.
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--dev", "/dev",
        "--ro-bind", str(python_root), str(python_root),
        "--tmpfs", "/tmp",
    ]
    # fmt: on

    for extra in ["/opt/venv", "/opt/conda"]:
        path_obj = Path(extra)
        if path_obj.exists() and path_obj != python_root:
            cmd += ["--ro-bind", extra, extra]

    # A venv python often links to a base interpreter outside the venv; bind it read-only.
    base = Path(os.path.realpath(sys.executable)).parent.parent
    if base != python_root and base.exists():
        _widen_ancestors_for_traversal(base)
        cmd += ["--ro-bind", str(base), str(base)]

    # DR_PYTHON_WORKDIR was unset in the eval: model code runs in the sandbox's tmpfs /tmp.
    workdir = os.environ.get("DR_PYTHON_WORKDIR", "").strip()
    if workdir:
        workdir = os.path.realpath(workdir)
    if workdir and workdir != "/" and Path(workdir).is_dir():
        cmd += ["--ro-bind", workdir, workdir, "--chdir", workdir]
    else:
        cmd += ["--chdir", "/tmp"]

    return cmd


# Port of the original harness's _ENV_ALLOWLIST. The only variables model
# code sees.
_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "TZ",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONIOENCODING",
        "PYTHONHASHSEED",
        "PYTHONDONTWRITEBYTECODE",
        "MPLCONFIGDIR",
        "VIRTUAL_ENV",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "PIP_DISABLE_PIP_VERSION_CHECK",
        "PIP_NO_INPUT",
        "PIP_DEFAULT_TIMEOUT",
        "PIP_RETRIES",
        "PIP_CACHE_DIR",
        "PIP_NO_COLOR",
        "PIP_QUIET",
    }
)
_ENV_ALLOWED_PREFIXES = ("LC_",)
_URL_USERINFO = re.compile(r"[a-z][a-z0-9+.\-]*://[^/\s:@]+:[^/\s@]+@", re.I)
_ENV_SECRET_MARKERS = (
    "KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
    "SESSION",
    "COOKIE",
    "PRIVATE",
    "SIGNATURE",
    "AWS_",
    "OPENAI",
    "ANTHROPIC",
    "GOOGLE",
    "GEMINI",
    "LITELLM",
    "SERPER",
    "SERP",
    "JINA",
    "HF_",
    "HUGGINGFACE",
)


# Port of the original harness's _scrub_env.
def _scrub_env(env: Dict[str, str]) -> Dict[str, str]:
    """Reduce ``env`` to the allowlist, dropping any name or value that looks like a credential."""
    kept = {}
    for name, value in (env or {}).items():
        upper = name.upper()
        if isinstance(value, str) and _URL_USERINFO.search(value):
            continue
        if any(marker in upper for marker in _ENV_SECRET_MARKERS):
            continue
        if upper in _ENV_ALLOWLIST or upper.startswith(_ENV_ALLOWED_PREFIXES):
            kept[name] = value
    return kept


# Port of the original harness's _build_env_with_site_packages.
def _build_env_with_site_packages(python_root: Path) -> Dict[str, str]:
    """An environment whose PYTHONPATH includes the site-packages under python_root."""
    env = os.environ.copy()
    site_packages = (
        python_root / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    if site_packages.exists():
        env["PYTHONPATH"] = f"{str(site_packages)}:" + env.get("PYTHONPATH", "")
    return env


# Port of the original harness's _MAX_RESULT_CHARS_DEFAULT / _max_result_chars.
_MAX_RESULT_CHARS_DEFAULT = 1 << 20


def _max_result_chars() -> int:
    """Characters of stdout (and of stderr) kept from one run. 0 disables the bound.

    The truncation note the model reads names this variable. The eval's note had the internal
    harness's variable name at this place; the text is otherwise the same."""
    try:
        value = int(os.environ.get("DR_PYTHON_MAX_RESULT_CHARS", str(_MAX_RESULT_CHARS_DEFAULT)))
    except ValueError:
        return _MAX_RESULT_CHARS_DEFAULT
    if value < 0:
        logger.warning(
            "python sandbox: DR_PYTHON_MAX_RESULT_CHARS=%d is negative, which would "
            "remove the bound entirely; using the default %d. Set 0 to disable it deliberately.",
            value,
            _MAX_RESULT_CHARS_DEFAULT,
        )
        return _MAX_RESULT_CHARS_DEFAULT
    return value


# Port of the original harness's _read_capped.
def _read_capped(spool, limit: int) -> str:
    """Read back at most ``limit`` characters of what the sandbox wrote, and say so when there was
    more. Decoded with errors="replace": the stream is model-controlled."""
    spool.seek(0)
    if limit <= 0:
        return spool.read().decode("utf-8", "replace")
    consumed = spool.read(limit + 1)
    size = os.fstat(spool.fileno()).st_size
    text = consumed.decode("utf-8", "replace")
    if size <= len(consumed) and len(text) <= limit:
        return text
    return text[:limit] + (
        f"\n[truncated: {size} bytes written, DR_PYTHON_MAX_RESULT_CHARS={limit}]"
    )


# Port of the original harness's _local_python_interpreter_impl. The program
# text is verbatim, including the (always empty) replay loop of the state-persisting mode, which
# was off in the eval, except: two reworded comments, the memory limit filled in from
# SANDBOX_MEMORY_LIMIT_BYTES, and the added file-size limit (SANDBOX_MAX_FILE_BYTES) on the same
# line. The line count is the eval's, so traceback line numbers do not change.
def _local_python_interpreter_impl(
    environment: str, code: str, timeout: float, prior_cells: Sequence[str] = ()
) -> Dict[str, str]:
    """Run the code in a new interpreter, giving up after ``timeout`` seconds."""
    auto_print_code = textwrap.dedent(
        f"""
        import io
        import os
        import sys
        import traceback
        import resource
        from contextlib import redirect_stdout, redirect_stderr

        # Hide stderr matplotlib messages when its default config dir is not writable
        os.environ["MPLCONFIGDIR"] = "/tmp"

        # Limit the memory usage of this script to 10GB, and the size of each file it writes
        resource.setrlimit(resource.RLIMIT_AS, ({SANDBOX_MEMORY_LIMIT_BYTES}, {SANDBOX_MEMORY_LIMIT_BYTES})); resource.setrlimit(resource.RLIMIT_FSIZE, ({SANDBOX_MAX_FILE_BYTES}, {SANDBOX_MAX_FILE_BYTES}))

        def python_interpreter(code):
            stdout_buffer = io.StringIO()
            stderr_buffer = io.StringIO()
            # Explicit namespace dict: makes function/lambda/comprehension scopes
            # see top-level imports & variables. Without this, `import math; def f():
            # return math.pi` raises NameError because exec'd defs bind __globals__
            # to the module's globals, not the caller's locals.
            namespace = dict()

            # persist_state replay: earlier successful cells of this session, silenced. A cell that
            # raises on replay is skipped rather than surfaced -- its own run already reported it.
            for prior in {repr(list(prior_cells))}:
                try:
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        exec(prior, namespace)
                except BaseException:
                    pass

            with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
                try:
                    # First try to eval() in case it's an expression
                    try:
                        result = eval(code, namespace)
                        if result is not None:
                            print(result)
                    except SyntaxError:
                        # If it's not a simple expression, execute it as a statement
                        exec(code, namespace)
                except:
                    exc_type, exc_value, exc_tb = sys.exc_info()
                    # Find the last frame in the traceback (the one where the error occurred)
                    while exc_tb.tb_next is not None:
                        exc_tb = exc_tb.tb_next
                    print("Traceback (most recent call last):", file=sys.stderr)
                    print(f'  File "<string>", line {{exc_tb.tb_lineno}}, in <module>', file=sys.stderr)
                    formatted = traceback.format_exception_only(exc_type, exc_value)
                    print("".join(formatted), end="", file=sys.stderr)

            stdout_output = stdout_buffer.getvalue()
            stderr_output = stderr_buffer.getvalue()
            return stdout_output, stderr_output

        # Execute the user code using the exact same logic as python_interpreter.py
        stdout, stderr = python_interpreter({repr(code)})
        print(stdout, end="")
        if stderr:
            print(stderr, end="", file=sys.stderr)
        """
    ).strip()

    if environment == "bwrap":
        python_root = Path(sys.executable).parent.parent
        bwrap_command = _build_bwrap_command(python_root)
        # Exec the interpreter's real path: a symlink through /etc would not resolve in the sandbox.
        python_invocation = [os.path.realpath(sys.executable)]
        env = _scrub_env(_build_env_with_site_packages(python_root))
        command = bwrap_command + python_invocation + ["-c", auto_print_code]
    else:
        command = [sys.executable, "-c", auto_print_code]
        env = _scrub_env(dict(os.environ))

    # Spooled to files, not pipes, so the read back is bounded (see _read_capped).
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        run_fork_safe(
            command,
            stdout=out,
            stderr=err,
            env=env,
            timeout=timeout,
        )
        limit = _max_result_chars()
        return {"stdout": _read_capped(out, limit), "stderr": _read_capped(err, limit)}


# Port of the original harness's PythonInterpreter, as the eval built it:
# environment "bwrap" (R/utils.py resolve_python_interpreter_env default), persist_state False.
class PythonInterpreter:
    name = "python_interpreter"
    json_schema = PYTHON_JSON_SCHEMA

    def __init__(
        self,
        environment: Literal["bwrap", "local"] = "bwrap",
        timeout_seconds: float = PYTHON_TIMEOUT_SECONDS,
        blocked_benchmark: Optional[str] = None,
    ):
        if environment not in ("bwrap", "local"):
            raise ValueError(f"environment must be 'bwrap' or 'local', got {environment!r}")
        self.environment = environment
        self.timeout_seconds = timeout_seconds
        # The gate key (hle / gaia / browsecomp / deepsearchqa), or None for no gate.
        self.blocked_benchmark = blocked_benchmark

        # Fail early when bubblewrap is missing.
        if environment == "bwrap":
            try:
                run_fork_safe(["bwrap", "--version"], check=True, capture_output=True)
            except FileNotFoundError:
                raise RuntimeError(
                    "bwrap (bubblewrap) is not installed. "
                    "Install with: `sudo apt-get install bubblewrap` or include it in the Dockerfile."
                )

    # Port of experimental.py:PythonInterpreter.local_python_interpreter.
    def python_interpreter(self, code):
        try:
            return _local_python_interpreter_impl(
                self.environment,
                code,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            raise LLMToolException(
                f"Python execution timed out after {self.timeout_seconds} seconds"
            )
        except Exception as exc:
            raise LLMToolException(str(exc))

    def __call__(self, code: str):
        """
        Execute Python code and get the execution results. Each call runs in a fresh process, so variables and imports do NOT persist between calls.
        **Make sure to use print() for any output you want to see in the results.**
        Args:
            code: The Python code to execute. Remember to use print() statements for any output you want to see.
        """
        return self._execute(code)

    # Port of experimental.py:PythonInterpreter._execute. The item guard was off.
    def _execute(self, code: str):
        # The source gate: code that names a withheld source is refused before it runs.
        markers = blocked_markers_in_text(code, self.blocked_benchmark)
        if markers:
            logger.warning(
                "[python_interpreter] refused: code references withheld benchmark "
                "source(s) %s for gated benchmark %r",
                markers,
                self.blocked_benchmark,
            )
            return BLOCKED_NOTICE

        result = self.python_interpreter(code)

        # Any stderr (a traceback, or a library warning) makes the whole result an error.
        if result["stderr"]:
            raise LLMToolException(json.dumps(result))
        return json.dumps(result)
